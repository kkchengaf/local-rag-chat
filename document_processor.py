"""
Document Processor module.

Handles document loading, processing, and vector store management.
"""

import os
import json
import tempfile
import hashlib
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Any

import chromadb
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

from config import CHROMA_DB_PATH, METADATA_FILE


# ============================================
# Document ID Generation
# ============================================

def generate_doc_id(filename: str) -> str:
    """根據檔案名稱和時間生成唯一 ID"""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    hash_obj = hashlib.md5(f"{filename}_{timestamp}".encode())
    return f"doc_{hash_obj.hexdigest()[:8]}"


# ============================================
# Metadata Management
# ============================================

def load_documents_metadata() -> List[Dict]:
    """載入文檔元數據"""
    if not os.path.exists(METADATA_FILE):
        return []

    try:
        with open(METADATA_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return []


def save_documents_metadata(metadata: List[Dict]):
    """保存文檔元數據"""
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    with open(METADATA_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)


# ============================================
# Vector Store Management
# ============================================

def create_embedding_model(embedding_model_name: str) -> OllamaEmbeddings:
    """建立 embedding 模型"""
    return OllamaEmbeddings(model=embedding_model_name)


def load_vector_store(embedding_model_name: str) -> Tuple[Optional[Chroma], List[Dict]]:
    """
    從硬碟載入向量資料庫

    Returns:
        (vector_store, metadata) 或 (None, [])
    """
    if not os.path.exists(CHROMA_DB_PATH):
        return None, []

    try:
        embeddings = create_embedding_model(embedding_model_name)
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


def get_vector_store_count(vector_store: Chroma) -> int:
    """取得向量資料庫中的文檔數量"""
    return len(vector_store.get()["ids"])


# ============================================
# Document Processing
# ============================================

def process_pdf_file(file, chunk_size: int, chunk_overlap: int) -> Tuple[List[Document], Dict]:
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


def create_vector_store(files, embedding_model_name: str, chunk_size: int, chunk_overlap: int) -> Chroma:
    """建立新的向量資料庫"""
    all_splits = []
    all_metadata = []

    # 處理每個文件
    for file in files:
        splits, metadata = process_pdf_file(file, chunk_size, chunk_overlap)
        all_splits.extend(splits)
        all_metadata.append(metadata)

    if not all_splits:
        raise ValueError("沒有有效的文檔內容")

    # 建立向量資料庫
    embeddings = create_embedding_model(embedding_model_name)

    vector_store = Chroma.from_documents(
        documents=all_splits,
        embedding=embeddings,
        collection_name="rag_collection",
        persist_directory=CHROMA_DB_PATH
    )

    # 保存元數據
    save_documents_metadata(all_metadata)

    return vector_store


def add_documents_to_store(files, vector_store: Chroma, embedding_model_name: str, chunk_size: int, chunk_overlap: int):
    """向現有向量資料庫新增文檔"""
    all_splits = []
    new_metadata = []

    # 讀取現有 metadata
    existing_metadata = load_documents_metadata()
    existing_names = {doc["name"] for doc in existing_metadata}

    for file in files:
        if file.name in existing_names:
            print(f"文檔 {file.name} 已存在，跳過")
            continue

        splits, metadata = process_pdf_file(file, chunk_size, chunk_overlap)
        all_splits.extend(splits)
        new_metadata.append(metadata)

    if not all_splits:
        return

    # 添加到向量資料庫
    vector_store.add_documents(documents=all_splits)

    # 更新 metadata
    existing_metadata.extend(new_metadata)
    save_documents_metadata(existing_metadata)


def remove_documents(doc_ids: List[str], embedding_model_name: str):
    """從向量資料庫移除指定文檔"""
    # 讀取現有向量資料
    embeddings = create_embedding_model(embedding_model_name)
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


# ============================================
# Utility Functions
# ============================================

def check_vector_store_exists() -> bool:
    """檢查向量資料庫是否存在"""
    return os.path.exists(CHROMA_DB_PATH)


def get_document_list() -> List[Dict]:
    """取得已索引的文檔列表"""
    return load_documents_metadata()
