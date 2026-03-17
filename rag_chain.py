"""
RAG Chain module.

Handles RAG chain creation and document retrieval.
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langsmith import traceable

from hybrid_retriever import create_hybrid_retriever
from query_processor import create_query_processor
from prompts import get_qa_prompt


# ============================================
# RAG Chain Creation
# ============================================

@traceable
def create_rag_chain(
    vector_store: Chroma,
    model_name: str,
    temperature: float,
    use_hybrid: bool = True,
    num_retrieved: int = 5,
    use_query_expansion: bool = False,
    use_subquestions: bool = False
):
    """
    建立 RAG 問答鏈

    Args:
        vector_store: Chroma 向量資料庫
        model_name: LLM 模型名稱
        temperature: 生成溫度
        use_hybrid: 是否使用混合檢索 (BM25 + Vector)
        num_retrieved: 檢索文檔數
        use_query_expansion: 是否使用查詢擴展
        use_subquestions: 是否使用子問題生成

    Returns:
        RAG Chain 實例
    """
    # 初始化 LLM
    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
        stream=True
    )

    # 創建基礎檢索器
    if use_hybrid:
        base_retriever = create_hybrid_retriever(
            vector_store=vector_store,
            k=num_retrieved
        )
    else:
        base_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": num_retrieved,
            }
        )
    
    # 如果啟用查詢處理，包裝檢索器
    if use_query_expansion or use_subquestions:
        retriever = create_query_processor(
            llm=llm,
            retriever=base_retriever,
            enable_expansion=use_query_expansion,
            enable_subquestions=use_subquestions,
            max_subquestions=3
        )
    else:
        retriever = base_retriever

    # 獲取 Prompt
    prompt = get_qa_prompt()

    # 構建 Chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm  
        | StrOutputParser()
    )

    return chain


# ============================================
# Document Retrieval
# ============================================

def retrieve_documents(
    vector_store: Chroma,
    query: str,
    use_hybrid: bool = True,
    num_retrieved: int = 5,
    use_query_expansion: bool = False,
    use_subquestions: bool = False,
    llm_model: str = "gemma3:12b"
) -> List[Dict[str, Any]]:
    """
    檢索相關文檔

    Args:
        vector_store: Chroma 向量資料庫
        query: 用戶問題
        use_hybrid: 是否使用混合檢索 (BM25 + Vector)
        num_retrieved: 檢索文檔數
        use_query_expansion: 是否使用查詢擴展
        use_subquestions: 是否使用子問題生成
        llm_model: LLM 模型名稱

    Returns:
        文檔列表，每個包含 page_content, metadata, distance
    """
    # 初始化 LLM
    llm = ChatOllama(
        model=llm_model,
        temperature=0.0
    )
    
    # 創建基礎檢索器
    if use_hybrid:
        base_retriever = create_hybrid_retriever(
            vector_store=vector_store,
            k=num_retrieved
        )
    else:
        base_retriever = vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={
                "k": num_retrieved,
            }
        )
    
    # 如果啟用查詢處理
    if use_query_expansion or use_subquestions:
        retriever = create_query_processor(
            llm=llm,
            retriever=base_retriever,
            enable_expansion=use_query_expansion,
            enable_subquestions=use_subquestions,
            max_subquestions=3
        )
    else:
        retriever = base_retriever
    
    docs = retriever.invoke(query)

    # 格式化結果
    results = []
    for i, doc in enumerate(docs):
        # 嘗試獲取 distance（如果有的話）
        distance = None
        if hasattr(doc, 'metadata') and 'distance' in doc.metadata:
            distance = doc.metadata['distance']

        results.append({
            "index": i + 1,
            "content": doc.page_content,
            "metadata": doc.metadata,
            "distance": distance,
            "doc_name": doc.metadata.get("doc_name", "未知文檔"),
            "source": f"來源 {i+1}: {doc.metadata.get('doc_name', '未知')}"
        })

    return results


# ============================================
# Context Formatting
# ============================================

def format_context_for_llm(docs: List[Dict[str, Any]]) -> str:
    """
    將檢索到的文檔格式化為傳給 LLM 的實際上下文字串

    Args:
        docs: 檢索到的文檔列表

    Returns:
        格式化的上下文字串
    """
    if not docs:
        return ""

    context_parts = []
    for i, doc in enumerate(docs):
        # 從結果中獲取 content
        content = doc.get("content", "")
        doc_name = doc.get("doc_name", f"文檔 {i+1}")

        # 添加來源標記
        context_parts.append(f"【來源 {i+1}】({doc_name}):\n{content}")

    # 用雙換行符連接
    return "\n\n".join(context_parts)
