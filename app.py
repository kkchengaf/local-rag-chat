"""
本地 RAG 文檔問答系統 (持久化版本)

本程式提供一個互動式的 Web 介面，讓用戶可以上傳 PDF 文檔，
並基於文檔內容進行智能問答。

新增功能 (持久化):
- 讀取：從硬碟載入已保存的向量資料庫
- Reindex：重新建立所有文檔的索引
- 加入新文檔：向現有資料庫新增文檔
- 移除舊文檔：從資料庫移除特定文檔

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
import json
import tempfile
import hashlib
import chromadb
from pathlib import Path
from datetime import datetime

# LangChain 相關導入
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langsmith import traceable

# Import hybrid retriever
from hybrid_retriever import HybridRetriever, create_hybrid_retriever

# Import query processor
from query_processor import QueryProcessor, create_query_processor


# ============================================
# 配置常量
# ============================================

# 向量資料庫持久化路徑
CHROMA_DB_PATH = "./chroma_db"
METADATA_FILE = os.path.join(CHROMA_DB_PATH, "documents_metadata.json")

# ============================================
# RAG 核心函數
# ============================================

def generate_doc_id(filename: str) -> str:
    """根據檔案名稱和時間生成唯一 ID"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    hash_obj = hashlib.md5(f"{filename}_{timestamp}".encode())
    return f"doc_{hash_obj.hexdigest()[:8]}"


def load_documents_metadata() -> list:
    """載入文檔元數據"""
    if not os.path.exists(METADATA_FILE):
        return []

    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return []


def save_documents_metadata(metadata: list):
    """保存文檔元數據"""
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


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


def process_pdf_file(file, chunk_size: int, chunk_overlap: int):
    """
    處理單個 PDF 文件

    Returns:
        (documents, metadata)
    """
    # 創建臨時文件
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.getvalue())
        tmp_path = tmp_file.name

    try:
        # 載入 PDF
        loader = PyPDFLoader(tmp_path)
        pages = loader.load()

        # 文本切分
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", "。", " ", ""]
        )
        splits = text_splitter.split_documents(pages)

        # 生成文檔 ID
        doc_id = generate_doc_id(file.name)

        # 為每個 chunk 添加元數據
        for split in splits:
            split.metadata["doc_id"] = doc_id
            split.metadata["doc_name"] = file.name

        # 返回文檔和元數據
        metadata = {
            "id": doc_id,
            "name": file.name,
            "page_count": len(pages),
            "chunk_count": len(splits),
            "timestamp": datetime.now().isoformat()
        }

        return splits, metadata

    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def create_vector_store(files, embedding_model_name: str, chunk_size: int, chunk_overlap: int):
    """建立新的向量資料庫"""
    all_splits = []
    all_metadata = []

    # 處理每個文件
    for file in files:
        with st.spinner(f"正在處理: {file.name}..."):
            splits, metadata = process_pdf_file(file, chunk_size, chunk_overlap)
            all_splits.extend(splits)
            all_metadata.append(metadata)

    if not all_splits:
        raise ValueError("沒有有效的文檔內容")

    # 建立向量資料庫
    embeddings = OllamaEmbeddings(model=embedding_model_name)

    vector_store = Chroma.from_documents(
        documents=all_splits,
        embedding=embeddings,
        collection_name="rag_collection",
        persist_directory=CHROMA_DB_PATH
    )

    # 保存元數據
    save_documents_metadata(all_metadata)

    return vector_store


def add_documents_to_store(files, vector_store, embedding_model_name: str, chunk_size: int, chunk_overlap: int):
    """向現有向量資料庫新增文檔"""
    all_splits = []
    new_metadata = []

    # 讀取現有 metadata
    existing_metadata = load_documents_metadata()
    existing_names = {doc["name"] for doc in existing_metadata}

    for file in files:
        if file.name in existing_names:
            st.warning(f"文檔 {file.name} 已存在，跳過")
            continue

        splits, metadata = process_pdf_file(file, chunk_size, chunk_overlap)
        all_splits.extend(splits)
        new_metadata.append(metadata)

    if not all_splits:
        st.info("沒有新文檔需要新增")
        return

    # 添加到向量資料庫
    vector_store.add_documents(documents=all_splits)

    # 更新 metadata
    existing_metadata.extend(new_metadata)
    save_documents_metadata(existing_metadata)


def remove_documents(doc_ids: list, embedding_model_name: str):
    """從向量資料庫移除指定文檔"""
    # 讀取現有向量資料
    embeddings = OllamaEmbeddings(model=embedding_model_name)
    vector_store = Chroma(
        client=chromadb.PersistentClient(path=CHROMA_DB_PATH),
        collection_name="rag_collection",
        embedding_function=embeddings
    )

    # 獲取所有 IDs
    all_data = vector_store.get()
    all_ids = all_data["ids"]
    all_metadatas = all_data["metadatas"]

    # 找出要保留的 IDs
    ids_to_keep = []
    for id_, meta in zip(all_ids, all_metadatas):
        if meta.get("doc_id") not in doc_ids:
            ids_to_keep.append(id_)

    # 重新建立向量資料庫（只保留未被刪除的文檔）
    # 這是一個相對簡單的實現，生產環境可能需要更高效的方法

    # 獲取要保留的文檔
    if ids_to_keep:
        kept_docs = vector_store.get(ids=ids_to_keep)
        documents = []
        metadatas = []
        ids = []

        for i, (doc, meta, id_) in enumerate(zip(kept_docs["documents"], kept_docs["metadatas"], kept_docs["ids"])):
            documents.append(doc)
            metadatas.append(meta)
            ids.append(id_)

        # 刪除舊的 collection
        vector_store.delete_collection()

        # 重新創建
        vector_store = Chroma.from_documents(
            documents=[Document(page_content=doc, metadata=meta) for doc, meta in zip(documents, metadatas)],
            embedding=embeddings,
            collection_name="rag_collection",
            persist_directory=CHROMA_DB_PATH,
            ids=ids
        )

    # 更新 metadata
    existing_metadata = load_documents_metadata()
    updated_metadata = [doc for doc in existing_metadata if doc["id"] not in doc_ids]
    save_documents_metadata(updated_metadata)

@traceable
def get_rag_chain(vector_store, model_name: str, temperature: float, use_hybrid: bool = True, num_retrieved: int = 5, use_query_expansion: bool = False, use_subquestions: bool = False):
    """
    建立 RAG 問答鏈

    Args:
        vector_store: Chroma 向量資料庫
        model_name: LLM 模型名稱
        temperature: 生成溫度
        use_hybrid: 是否使用混合檢索 (BM25 + Vector)
        num_retrieved: 檢索文檔數
        use_query_processing: 是否使用智能查詢處理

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
    if use_hybrid:
        # 使用混合檢索 (BM25 + Vector)
        base_retriever = create_hybrid_retriever(
            vector_store=vector_store,
            k=num_retrieved
        )
    else:
        # 使用純向量檢索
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



def retrieve_documents(vector_store, query: str, use_hybrid: bool = True, num_retrieved: int = 5, use_query_expansion: bool = False, use_subquestions: bool = False):
    """
    檢索相關文檔（不生成回答）

    Args:
        vector_store: Chroma 向量資料庫
        query: 用戶問題
        use_hybrid: 是否使用混合檢索 (BM25 + Vector)
        num_retrieved: 檢索文檔數
        use_query_expansion: 是否使用查詢擴展
        use_subquestions: 是否使用子問題生成

    Returns:
        文檔列表，每個包含 page_content, metadata, distance
    """
    # 初始化 LLM
    llm = ChatOllama(
        model="gemma3:12b",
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

def format_context_for_llm(docs: list) -> str:
    """
    將檢索到的文檔格式化為傳給 LLM 的實際上下文字串

    這就是 RAG Chain 中實際傳給 LLM 的 Context 內容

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
        "gemma3:12b",
        "qwen3.5:9b",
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
        [
            "bge-m3",
            "qwen3-embedding:0.6b"
         ],
        index=0,
        help="用於將文本轉換為向量"
    )

    st.divider()

    # 參數調整
    st.markdown("### ⚡ 檢索參數")
    
    # 混合檢索開關
    use_hybrid = st.toggle(
        "混合檢索 (BM25 + Vector)",
        value=True,
        help="啟用混合檢索可結合 BM25 關鍵字匹配和向量語意搜索，提升檢索準確度"
    )
    
    # 查詢處理開關（針對模糊查詢）
    use_query_expansion = st.toggle(
        "查詢擴展",
        value=True,
        help="使用 LLM 擴展模糊查詢的關鍵詞"
    )
    
    use_subquestions = st.toggle(
        "子問題生成",
        value=False,
        help="將複雜問題分解為多個簡單問題進行檢索"
    )
    
    use_query_processing = use_query_expansion or use_subquestions
    
    if use_hybrid:
        st.info("🔍 使用混合檢索：BM25 + 向量搜索 (RRF)")
    else:
        st.info("📊 使用純向量檢索")

    if use_query_expansion:
        st.info("🧠 使用查詢擴展")
    if use_subquestions:
        st.info("📝 使用子問題生成")

    st.divider()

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
        value=2,
        help="每次問答檢索的相關文檔數"
    )

    temperature = st.slider(
        "Temperature (創造性)",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="較低的值回答更精確，較高的值更有創意"
    )

    st.divider()

    # 系統狀態
    st.markdown("### 📊 系統狀態")
    if st.session_state.get("vector_store") is not None:
        st.success("✅ 向量資料庫已建立")
        doc_count = len(st.session_state.vector_store.get()["ids"])
        st.info(f"已索引文檔塊: {doc_count}")
    else:
        st.warning("⏳ 等待上傳文檔...")

    st.divider()

    # ============================================
    # 文檔管理區塊
    # ============================================
    st.markdown("### 📁 文檔管理")

    # 初始化 session state
    if "documents_metadata" not in st.session_state:
        st.session_state.documents_metadata = []

    # 讀取現有索引按鈕
    if st.button("📂 讀取現有索引", use_container_width=True):
        try:
            vector_store, metadata = load_vector_store(embedding_model)
            if vector_store is not None:
                st.session_state.vector_store = vector_store
                st.session_state.documents_metadata = metadata
                st.success(f"✅ 已載入索引，包含 {len(metadata)} 個文檔")
                st.rerun()
            else:
                st.warning("⚠️ 尚未建立任何索引")
        except Exception as e:
            st.error(f"❌ 載入失敗: {str(e)}")

    st.divider()

    # 新增文檔
    st.markdown("#### ➕ 新增文檔")
    new_files = st.file_uploader(
        "選擇要新增的 PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key="new_files_uploader",
        help="可一次選擇多個檔案"
    )

    if new_files and st.button("新增文檔", use_container_width=True):
        if st.session_state.vector_store is None:
            st.warning("⚠️ 請先讀取現有索引或建立新索引")
        else:
            with st.spinner("正在新增文檔..."):
                try:
                    add_documents_to_store(
                        new_files,
                        st.session_state.vector_store,
                        embedding_model,
                        chunk_size,
                        chunk_overlap
                    )
                    # 更新 metadata
                    metadata = load_documents_metadata()
                    st.session_state.documents_metadata = metadata
                    st.success(f"✅ 成功新增 {len(new_files)} 個文檔")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 新增失敗: {str(e)}")

    st.divider()

    # 重建索引
    st.markdown("#### 🔄 重建索引")

    rebuild_files = st.file_uploader(
        "選擇要建立索引的 PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key="rebuild_files_uploader",
        help="選擇要重新建立索引的文檔（會清除現有索引）"
    )

    if rebuild_files and st.button("🔁 重建索引", use_container_width=True):
        with st.spinner("正在重建索引，這可能需要幾分鐘..."):
            try:
                # 清除現有索引
                if os.path.exists(CHROMA_DB_PATH):
                    import shutil
                    shutil.rmtree(CHROMA_DB_PATH)
                os.makedirs(CHROMA_DB_PATH, exist_ok=True)

                # 建立新索引
                vector_store = create_vector_store(
                    rebuild_files,
                    embedding_model,
                    chunk_size,
                    chunk_overlap
                )

                st.session_state.vector_store = vector_store
                st.session_state.documents_metadata = load_documents_metadata()
                st.success(f"✅ 索引重建完成，包含 {len(rebuild_files)} 個文檔")
                st.rerun()
            except Exception as e:
                st.error(f"❌ 重建失敗: {str(e)}")

    st.divider()

    # 移除文檔
    st.markdown("#### 🗑️ 移除文檔")

    metadata = load_documents_metadata()
    if metadata:
        doc_options = {doc["id"]: doc["name"] for doc in metadata}
        selected_docs = st.multiselect(
            "選擇要移除的文檔",
            options=list(doc_options.keys()),
            format_func=lambda x: doc_options.get(x, x),
            help="選擇要移除的文檔"
        )

        if selected_docs and st.button("移除選中文檔", use_container_width=True):
            with st.spinner("正在移除文檔..."):
                try:
                    remove_documents(selected_docs, embedding_model)
                    st.session_state.documents_metadata = load_documents_metadata()
                    # 重新載入向量資料庫
                    vector_store, _ = load_vector_store(embedding_model)
                    st.session_state.vector_store = vector_store
                    st.success(f"✅ 已移除 {len(selected_docs)} 個文檔")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 移除失敗: {str(e)}")

        # 顯示已索引的文檔列表
        st.markdown("**已索引文檔：**")
        for doc in metadata:
            st.markdown(f"- {doc['name']} ({doc['page_count']} 頁)")
    else:
        st.info("尚無已索引的文檔")

    st.divider()

    # 清空對話記錄按鈕
    if st.button("🗑️ 清空對話記錄", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================
# 初始化 Session State
# ============================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None



# ============================================
# 聊天界面
# ============================================

# 顯示說明
if not st.session_state.messages:
    st.markdown("""
    ### 👋 歡迎使用本地 RAG 問答系統！

    使用說明：
    1. 在左側點擊「讀取現有索引」載入已保存的向量資料庫
    2. 或點擊「重建索引」上傳新的 PDF 文檔
    3. 在下方輸入框提問

    **功能說明**：
    - 📂 讀取現有索引：從硬碟載入已保存的向量資料
    - ➕ 新增文檔：向現有資料庫加入新文檔
    - 🔄 重建索引：清除舊索引，重新建立
    - 🗑️ 移除文檔：從資料庫刪除特定文檔
    """)

# 顯示歷史訊息
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

       # 如果是助手的回應，且有來源資料，顯示來源
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            # 顯示個別來源
            with st.expander("📖 查看個別來源文檔"):
                for source in message["sources"]:
                    st.markdown(f"**來源 {source['index']}: {source['doc_name']}**")
                    #st.markdown(f"```\n{source['content'][:500]}...\n```" if len(source["content"]) > 500 else f"```\n{source['content']}\n```")
                    st.markdown(f"```\n{source['content']}\n```")
                    st.divider()

# 處理用戶輸入
if prompt := st.chat_input("請輸入關於文檔的問題..."):
    # 檢查是否已處理文檔
    if st.session_state.vector_store is None:
        st.warning("⚠️ 請先在左側讀取現有索引或建立新索引！")
    else:
        # 1. 先檢索相關文檔
        with st.spinner("🔍 正在檢索相關文檔..."):
            try:
                retrieved_docs = retrieve_documents(
                    st.session_state.vector_store, 
                    prompt,
                    use_hybrid=use_hybrid,
                    num_retrieved=num_retrieved,
                    use_query_expansion=use_query_expansion,
                    use_subquestions=use_subquestions
                )
            except Exception as e:
                st.error(f"檢索失敗: {str(e)}")
                retrieved_docs = []

        # 2. 顯示用戶訊息
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "sources": None
        })

        # 3. 生成回答
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                # 獲取 RAG Chain
                chain = get_rag_chain(
                    st.session_state.vector_store,
                    selected_model,
                    temperature,
                    use_hybrid=use_hybrid,
                    num_retrieved=num_retrieved,
                    use_query_expansion=use_query_expansion,
                    use_subquestions=use_subquestions
                )

                # 流式輸出
                for chunk in chain.stream(prompt):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # 顯示來源文檔
                if retrieved_docs:                    
                    with st.expander(f"📖 查看參考文檔 ({len(retrieved_docs)} 個)"):
                        for doc in retrieved_docs:
                            st.markdown(f"**來源 {doc['index']}: {doc['doc_name']}**")
                            # 顯示部分內容
                            content_preview = doc['content'][:500] + "..." if len(doc['content']) > 500 else doc['content']
                            st.markdown(content_preview)
                            st.divider()

                # 4. 記錄助手訊息（包含來源）
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_response,
                    "sources": retrieved_docs
                })

            except Exception as e:
                error_msg = f"生成回答時發生錯誤: {str(e)}"
                st.error(error_msg)
                st.info("💡 提示: 請確認 Ollama 服務正在運行 (在終端執行 'ollama serve')")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": "抱歉，發生錯誤。請檢查 Ollama 服務是否正常運行。",
                    "sources": None
                })



# ============================================
# 頁腳
# ============================================

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "本地 RAG 文檔問答系統 (持久化版) | 使用 LangChain + Ollama + Streamlit"
    "</div>",
    unsafe_allow_html=True
)
