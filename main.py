

import os
import json
import tempfile
import hashlib
import chromadb
from pathlib import Path
from datetime import datetime

from langchain.agents import create_agent
from langchain.messages import ToolMessage
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain.agents.middleware import dynamic_prompt, ModelRequest
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain.tools import tool

# Import hybrid retriever
from hybrid_retriever import create_hybrid_retriever

# ============================================
# 配置常量
# ============================================

# 向量資料庫持久化路徑
CHROMA_DB_PATH = "./chroma_db"
METADATA_FILE = os.path.join(CHROMA_DB_PATH, "documents_metadata.json")


def load_documents_metadata() -> list:
    """載入文檔元數據"""
    if not os.path.exists(METADATA_FILE):
        return []

    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return []
    
def load_vector_store(embedding_model_name: str):
    """
    從硬碟載入向量資料庫

    Returns:
        (vector_store, metadata) 或 (None, [])
    """
    if not os.path.exists(CHROMA_DB_PATH):
        return None, []

    try:
        embeddings = OllamaEmbeddings(model=embedding_model_name)
        vector_store = Chroma(
            client=chromadb.PersistentClient(path=CHROMA_DB_PATH),
            collection_name="rag_collection",
            embedding_function=embeddings
        )

        # 嘗試獲取文檔數量
        count = len(vector_store.get()["ids"])
        if count == 0:
            return None, []

        metadata = load_documents_metadata()
        return vector_store, metadata

    except Exception as e:
        print(f"載入向量資料庫失敗: {e}")
        return None, []


vector_store, metadata = load_vector_store("qwen3-embedding:0.6b")

print("已載入{}條文檔元數據".format(vector_store._collection.count()))

# Create hybrid retriever for better search results
hybrid_retriever = create_hybrid_retriever(vector_store, k=5)

class RetrievalToolMessage(ToolMessage):
    """Pretty-prints only retrieval pages."""    
    def pretty_print(self, **kwargs) -> None:
        print(f"Name: {self.name}")
        print("\nRetrieved pages:")
        for page in self.pages:
            print(f"- {page}")

# Construct a tool for retrieving context
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query.
    Args:
        query: The question to retrieve information for.
        Returns: 
        A string containing the retrieved information, and a list of the retrieved documents' content snippets.
    """
    retrieved_docs = hybrid_retriever.get_relevant_documents(query)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    return serialized, [doc.page_content[:20] + doc.page_content[-20:] for doc in retrieved_docs]

tools = [retrieve_context]

system_prompt = ("""你是一個專業的文檔問答助手。請根據以下提供的上下文 (Context) 回答用戶的問題。

要求：
1. 請只根據上下文回答，不要編造答案
2. 如果上下文中沒有相關信息，請明確說「抱歉，文件中沒有提到這個問題」
3. 請用繁體中文回答
4. 如果有多個相關信息，請綜合整理後回答

上下文 (Context):
{context}

問題 (Question):
{question}

回答 (Answer):""")


@dynamic_prompt
def prompt_with_context(request: ModelRequest) -> str:
    """Inject context into state messages."""
    last_query = request.state["messages"][-1].text
    retrieved_docs = hybrid_retriever.get_relevant_documents(last_query)

    docs_content = "\n\n".join(doc.page_content for doc in retrieved_docs)

    for doc in retrieved_docs:
        print("\n檢索到的文檔元數據：", doc.page_content[:20] + "..." + doc.page_content[-20:])

    system_message = (
        """你是一個專業的文檔問答助手。請根據以下提供的上下文 (Context) 回答用戶的問題。
        要求：
        1. 請只根據上下文回答，不要編造答案
        2. 如果上下文中沒有相關信息，請明確說「抱歉，文件中沒有提到這個問題」
        3. 請用繁體中文回答
        4. 如果有多個相關信息，請綜合整理後回答

        上下文 (Context):
        "\n\n"""f"{docs_content}"
        """

        問題 (Question):
        {question}

        回答 (Answer):"""
    )

    return system_message


queries = [    
    "中國的一切權力屬於?",
    "基本法有多少條?",
    "香港的行政長官由誰選舉產生?",
    "城市的土地屬於誰所有?",
    "中國的行政區域劃分",
    "全國人大代表如何產生?",
]

for query in queries:
    # Use hybrid search for better retrieval results
    retrieved_docs = hybrid_retriever.get_relevant_documents(query)

    print(f"\n問題: {query}")
    print("檢索到的相關文檔：")
    for i, doc in enumerate(retrieved_docs):
        print(f"- {doc.page_content[:20]}...{doc.page_content[-20:]} (排名: {i+1})")

exit()


model =  ChatOllama(
    model="gemma3:12b",
    temperature=0.3,
    stream=True
)

agent = create_agent(
    model, 
    #tools, 
    middleware=[prompt_with_context],
    #system_prompt=system_prompt
)

for query in queries:
    for event in agent.stream(
        {"messages": [{"role": "user", "content": query}]},
        stream_mode="values",
    ):
        event["messages"][-1].pretty_print()