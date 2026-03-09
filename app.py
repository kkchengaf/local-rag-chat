"""
本地 RAG 文檔問答系統

本程式提供一個互動式的 Web 介面，讓用戶可以上傳 PDF 文檔，
並基於文檔內容進行智能問答。

技術架構:
- 前端: Streamlit
- LLM: Ollama (本地運行)
- 向量資料庫: ChromaDB
- RAG: LangChain

使用方法:
1. 確保 Ollama 服務正在運行: ollama serve
2. 下載模型: ollama pull gemma2:2b
3. 啟動應用: streamlit run app.py
"""

import streamlit as st
import os
import tempfile
from pathlib import Path

# LangChain 相關導入
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ============================================
# 頁面配置
# ============================================

st.set_page_config(
    page_title="本地 RAG 文檔問答助手",
    page_icon="📚",
    layout="wide"
)

st.title("📚 本地 RAG 文檔問答助手")
st.markdown("---")


# ============================================
# 側邊欄設置
# ============================================

with st.sidebar:
    st.header("⚙️ 系統設置")

    # 模型選擇
    st.markdown("### 🤖 LLM 模型")
    model_options = [
        "gemma2:2b",
        "llama3.2:1b",
        "llama3.2",
        "mistral",
        "phi3"
    ]
    selected_model = st.selectbox(
        "選擇 Ollama 模型",
        model_options,
        index=0,
        help="選擇要在問答中使用的語言模型"
    )

    st.info(f"當前模型: **{selected_model}**")

    st.divider()

    # Embedding 模型選擇
    st.markdown("### 📊 Embedding 模型")
    embedding_model = st.selectbox(
        "選擇向量化模型",
        ["gemma2:2b", "nomic-embed-text", "mxbai-embed-large"],
        index=0,
        help="用於將文本轉換為向量"
    )

    st.divider()

    # 文件上傳
    st.markdown("### 📄 文檔上傳")
    uploaded_file = st.file_uploader(
        "上傳 PDF 文檔",
        type=["pdf"],
        help="支援 PDF 格式，200頁以內效果最佳"
    )

    # 參數調整
    st.divider()
    st.markdown("### ⚡ 檢索參數")

    chunk_size = st.slider(
        "Chunk Size (字符數)",
        min_value=500,
        max_value=2000,
        value=1000,
        step=100,
        help="每個文本塊的字符數"
    )

    chunk_overlap = st.slider(
        "Chunk Overlap (重疊)",
        min_value=50,
        max_value=500,
        value=200,
        step=50,
        help="相鄰文本塊之間的重疊字符數"
    )

    num_retrieved = st.slider(
        "檢索文檔數",
        min_value=1,
        max_value=10,
        value=4,
        help="每次問答檢索的相關文檔數"
    )

    temperature = st.slider(
        "Temperature (創造性)",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.1,
        help="較低的值回答更精確，較高的值更有創意"
    )

    st.divider()

    # 系統狀態
    st.markdown("### 📊 系統狀態")
    if st.session_state.get("vector_store") is not None:
        st.success("✅ 向量資料庫已建立")
        doc_count = len(st.session_state.vector_store.get())
        st.info(f"已索引文檔塊: {doc_count}")
    else:
        st.warning("⏳ 等待上傳文檔...")

    # 清空文檔按鈕
    if st.button("🗑️ 清空對話記錄", use_container_width=True):
        st.session_state.messages = []
        st.session_state.vector_store = None
        st.rerun()


# ============================================
# 初始化 Session State
# ============================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# ============================================
# RAG 核心函數
# ============================================

def process_pdf(file, embedding_model_name: str, chunk_size: int, chunk_overlap: int):
    """
    處理 PDF 文件：讀取、切分、建立向量庫

    Args:
        file: 上傳的 PDF 文件
        embedding_model_name: 用於向量化的模型名稱
        chunk_size: 文本塊大小
        chunk_overlap: 文本塊重疊大小

    Returns:
        Chroma 向量資料庫實例
    """
    # 創建臨時文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.getvalue())
        tmp_path = tmp_file.name

    try:
        # A. 載入 PDF
        st.info("📖 正在讀取 PDF 文件...")
        loader = PyPDFLoader(tmp_path)
        documents = loader.load()
        st.success(f"✅ 已讀取 {len(documents)} 頁")

        # B. 文本切分
        st.info("✂️ 正在切分文本...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", " ", ""]
        )
        splits = text_splitter.split_documents(documents)
        st.success(f"✅ 已切分為 {len(splits)} 個文本塊")

        # C. 向量化並存儲
        st.info("🔢 正在建立向量索引...")
        embeddings = OllamaEmbeddings(model=embedding_model_name)

        # 使用臨時目錄存儲向量資料庫
        chroma_dir = tempfile.mkdtemp(prefix="chroma_")

        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name="rag_collection",
            persist_directory=chroma_dir
        )
        st.success("✅ 向量索引建立完成！")

        return vectorstore

    finally:
        # 清理臨時文件
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def get_rag_chain(vector_store, model_name: str, temperature: float):
    """
    建立 RAG 問答鏈

    Args:
        vector_store: Chroma 向量資料庫
        model_name: LLM 模型名稱
        temperature: 生成溫度

    Returns:
        RAG Chain 實例
    """
    # 初始化 LLM
    llm = ChatOllama(
        model=model_name,
        temperature=temperature,
        stream=True
    )

    # 檢索器配置
    retriever = vector_store.as_retriever(
        search_type="mmr",  # Maximum Marginal Relevance
        search_kwargs={
            "k": num_retrieved,
            "fetch_k": num_retrieved * 2
        }
    )

    # Prompt 模板
    template = """你是一個專業的文檔問答助手。請根據以下提供的上下文 (Context) 回答用戶的問題。

要求：
1. 請只根據上下文回答，不要編造答案
2. 如果上下文中沒有相關信息，請明確說「抱歉，文件中沒有提到這個問題」
3. 請用繁體中文回答
4. 如果有多個相關信息，請綜合整理後回答

上下文 (Context):
{context}

問題 (Question):
{question}

回答 (Answer):"""

    prompt = ChatPromptTemplate.from_template(template)

    # 構建 Chain
    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain


# ============================================
# 主邏輯：處理文件上傳
# ============================================

if uploaded_file is not None and st.session_state.vector_store is None:
    with st.spinner("正在處理文檔，這可能需要幾分鐘..."):
        try:
            st.session_state.vector_store = process_pdf(
                uploaded_file,
                embedding_model,
                chunk_size,
                chunk_overlap
            )
            st.rerun()
        except Exception as e:
            st.error(f"處理文檔時發生錯誤: {str(e)}")
            st.info("提示: 請確認 PDF 檔案格式正確，且非加密保護")


# ============================================
# 聊天界面
# ============================================

# 顯示說明
if not st.session_state.messages:
    st.markdown("""
    ### 👋 歡迎使用本地 RAG 問答系統！

    使用說明：
    1. 在左側上傳 PDF 文檔
    2. 等待向量索引建立完成
    3. 在下方輸入框提問

    **注意**：首次建立索引可能需要幾分鐘時間，取決於您的電腦性能和文檔大小。
    """)

# 顯示歷史訊息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# 處理用戶輸入
if prompt := st.chat_input("請輸入關於文檔的問題..."):
    # 檢查是否已處理文檔
    if st.session_state.vector_store is None:
        st.warning("⚠️ 請先上傳 PDF 文檔！")
    else:
        # 1. 顯示用戶訊息
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 2. 生成回答
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                # 獲取 RAG Chain
                chain = get_rag_chain(
                    st.session_state.vector_store,
                    selected_model,
                    temperature
                )

                # 流式輸出
                for chunk in chain.stream(prompt):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # 3. 記錄助手訊息
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response
                })

            except Exception as e:
                error_msg = f"生成回答時發生錯誤: {str(e)}"
                st.error(error_msg)
                st.info("💡 提示: 請確認 Ollama 服務正在運行 (在終端執行 'ollama serve')")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "抱歉，發生錯誤。請檢查 Ollama 服務是否正常運行。"
                })


# ============================================
# 頁腳
# ============================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "本地 RAG 文檔問答系統 | 使用 LangChain + Ollama + Streamlit"
    "</div>",
    unsafe_allow_html=True
)
