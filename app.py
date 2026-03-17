"""
本地 RAG 文檔問答系統 (Streamlit UI)

本程式提供一個互動式的 Web 介面，讓用戶可以上傳 PDF 文檔，
並基於文檔內容進行智能問答。

使用方法:
1. 確保 Ollama 服務正在運行: ollama serve
2. 下載模型: ollama pull gemma2:2b
3. 啟動應用: streamlit run app.py
"""

import streamlit as st
from config import (
    APP_TITLE, APP_ICON, APP_LAYOUT,
    DEFAULT_LLM_MODEL, LLM_MODEL_OPTIONS,
    DEFAULT_EMBEDDING_MODEL, EMBEDDING_MODEL_OPTIONS,
    DEFAULT_CHUNK_SIZE, CHUNK_SIZE_RANGE,
    DEFAULT_CHUNK_OVERLAP, CHUNK_OVERLAP_RANGE,
    DEFAULT_NUM_RETRIEVED, NUM_RETRIEVED_RANGE,
    ALLOWED_FILE_TYPES
)
from document_processor import (
    load_vector_store,
    create_vector_store,
    add_documents_to_store,
    remove_documents,
    get_vector_store_count,
    get_document_list,
    check_vector_store_exists
)
from rag_chain import create_rag_chain, retrieve_documents


# ============================================
# Page Configuration
# ============================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout=APP_LAYOUT
)

st.title(f"{APP_ICON} {APP_TITLE}")
st.markdown("---")


# ============================================
# Sidebar Settings
# ============================================

with st.sidebar:
    st.header("⚙️ 系統設置")

    # Model Selection
    st.markdown("### 🤖 LLM 模型")
    selected_model = st.selectbox(
        "選擇 Ollama 模型",
        LLM_MODEL_OPTIONS,
        index=0,
        help="選擇要在問答中使用的語言模型"
    )

    st.info(f"當前模型: **{selected_model}**")

    st.divider()

    # Embedding Model Selection
    st.markdown("### 📊 Embedding 模型")
    embedding_model = st.selectbox(
        "選擇向量化模型",
        EMBEDDING_MODEL_OPTIONS,
        index=0,
        help="用於將文本轉換為向量"
    )

    st.divider()

    # Retrieval Parameters
    st.markdown("### ⚡ 檢索參數")

    # Hybrid Search Toggle
    use_hybrid = st.toggle(
        "混合檢索 (BM25 + Vector)",
        value=True,
        help="啟用混合檢索可結合 BM25 關鍵字匹配和向量語意搜索"
    )

    # Query Expansion Toggle
    use_query_expansion = st.toggle(
        "查詢擴展",
        value=True,
        help="使用 LLM 擴展模糊查詢的關鍵詞"
    )

    # Sub-questions Toggle
    use_subquestions = st.toggle(
        "子問題生成",
        value=False,
        help="將複雜問題分解為多個簡單問題進行檢索"
    )

    st.divider()

    # Chunk Settings
    chunk_size = st.slider(
        "Chunk Size (字符數)",
        min_value=CHUNK_SIZE_RANGE[0],
        max_value=CHUNK_SIZE_RANGE[1],
        value=DEFAULT_CHUNK_SIZE,
        step=100,
        help="每個文本塊的字符數"
    )

    chunk_overlap = st.slider(
        "Chunk Overlap (重疊)",
        min_value=CHUNK_OVERLAP_RANGE[0],
        max_value=CHUNK_OVERLAP_RANGE[1],
        value=DEFAULT_CHUNK_OVERLAP,
        step=50,
        help="相鄰文本塊之間的重疊字符數"
    )

    num_retrieved = st.slider(
        "檢索文檔數",
        min_value=NUM_RETRIEVED_RANGE[0],
        max_value=NUM_RETRIEVED_RANGE[1],
        value=DEFAULT_NUM_RETRIEVED,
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

    # System Status
    st.markdown("### 📊 系統狀態")
    if st.session_state.get("vector_store") is not None:
        st.success("✅ 向量資料庫已建立")
        doc_count = get_vector_store_count(st.session_state.vector_store)
        st.info(f"已索引文檔塊: {doc_count}")
    else:
        st.warning("⏳ 等待上傳文檔...")

    st.divider()

    # Document Management
    st.markdown("### 📁 文檔管理")

    # Initialize session state
    if "documents_metadata" not in st.session_state:
        st.session_state.documents_metadata = []

    # Load Existing Index Button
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

    # Add New Documents
    st.markdown("#### ➕ 新增文檔")
    new_files = st.file_uploader(
        "選擇要新增的 PDF",
        type=ALLOWED_FILE_TYPES,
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
                    from document_processor import load_documents_metadata
                    metadata = load_documents_metadata()
                    st.session_state.documents_metadata = metadata
                    st.success(f"✅ 成功新增 {len(new_files)} 個文檔")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 新增失敗: {str(e)}")

    st.divider()

    # Rebuild Index
    st.markdown("#### 🔄 重建索引")

    rebuild_files = st.file_uploader(
        "選擇要建立索引的 PDF",
        type=ALLOWED_FILE_TYPES,
        accept_multiple_files=True,
        key="rebuild_files_uploader",
        help="選擇要重新建立索引的文檔（會清除現有索引）"
    )

    if rebuild_files and st.button("🔁 重建索引", use_container_width=True):
        import os
        from config import CHROMA_DB_PATH

        with st.spinner("正在重建索引，這可能需要幾分鐘..."):
            try:
                # Clear existing index
                if os.path.exists(CHROMA_DB_PATH):
                    import shutil
                    shutil.rmtree(CHROMA_DB_PATH)
                os.makedirs(CHROMA_DB_PATH, exist_ok=True)

                # Create new index
                vector_store = create_vector_store(
                    rebuild_files,
                    embedding_model,
                    chunk_size,
                    chunk_overlap
                )

                st.session_state.vector_store = vector_store
                from document_processor import load_documents_metadata
                st.session_state.documents_metadata = load_documents_metadata()
                st.success(f"✅ 索引重建完成，包含 {len(rebuild_files)} 個文檔")
                st.rerun()
            except Exception as e:
                st.error(f"❌ 重建失敗: {str(e)}")

    st.divider()

    # Remove Documents
    st.markdown("#### 🗑️ 移除文檔")

    from document_processor import load_documents_metadata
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
                    # Reload vector store
                    vector_store, _ = load_vector_store(embedding_model)
                    st.session_state.vector_store = vector_store
                    st.success(f"✅ 已移除 {len(selected_docs)} 個文檔")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ 移除失敗: {str(e)}")

        # Show indexed documents
        st.markdown("**已索引文檔：**")
        for doc in metadata:
            st.markdown(f"- {doc['name']} ({doc['page_count']} 頁)")
    else:
        st.info("尚無已索引的文檔")

    st.divider()

    # Clear Chat History
    if st.button("🗑️ 清空對話記錄", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ============================================
# Initialize Session State
# ============================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None


# ============================================
# Chat Interface
# ============================================

# Show instructions if no messages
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

# Show message history
for idx, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources if available
        if message["role"] == "assistant" and "sources" in message and message["sources"]:
            with st.expander("📖 查看個別來源文檔"):
                for source in message["sources"]:
                    st.markdown(f"**來源 {source['index']}: {source['doc_name']}**")
                    st.markdown(f"```\n{source['content']}\n```")
                    st.divider()


# ============================================
# Handle User Input
# ============================================

if prompt := st.chat_input("請輸入關於文檔的問題..."):
    # Check if documents are loaded
    if st.session_state.vector_store is None:
        st.warning("⚠️ 請先在左側讀取現有索引或建立新索引！")
    else:
        # 1. Retrieve relevant documents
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

        # 2. Display user message
        st.chat_message("user").markdown(prompt)
        st.session_state.messages.append({
            "role": "user",
            "content": prompt,
            "sources": None
        })

        # 3. Generate response
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""

            try:
                # Get RAG Chain
                chain = create_rag_chain(
                    st.session_state.vector_store,
                    selected_model,
                    temperature,
                    use_hybrid=use_hybrid,
                    num_retrieved=num_retrieved,
                    use_query_expansion=use_query_expansion,
                    use_subquestions=use_subquestions
                )

                # Stream output
                for chunk in chain.stream(prompt):
                    full_response += chunk
                    message_placeholder.markdown(full_response + "▌")

                message_placeholder.markdown(full_response)

                # Show source documents
                if retrieved_docs:                    
                    with st.expander(f"📖 查看參考文檔 ({len(retrieved_docs)} 個)"):
                        for doc in retrieved_docs:
                            st.markdown(f"**來源 {doc['index']}: {doc['doc_name']}**")
                            content_preview = doc['content'][:500] + "..." if len(doc['content']) > 500 else doc['content']
                            st.markdown(content_preview)
                            st.divider()

                # 4. Save assistant message with sources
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
# Footer
# ============================================

st.markdown("---")
st.markdown(
    f"<div style='text-align: center; color: gray;'>"
    f"本地 RAG 文檔問答系統 | 使用 LangChain + Ollama + Streamlit"
    f"</div>",
    unsafe_allow_html=True
)
