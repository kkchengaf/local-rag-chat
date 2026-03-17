"""
FastAPI Server for RAG Application

Provides REST API endpoints for:
- Document upload and indexing
- Reindexing
- Chat with RAG (streaming)
- Document management
"""

import os
import uuid
from typing import List, Optional, Dict, Any
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Query
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import chromadb
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from config import (
    CHROMA_DB_PATH, 
    DEFAULT_CHUNK_SIZE, 
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_NUM_RETRIEVED
)
from document_processor import (
    load_vector_store,
    create_vector_store,
    add_documents_to_store,
    remove_documents,
    load_documents_metadata,
    create_embedding_model
)
from rag_chain import create_rag_chain, retrieve_documents
from prompts import get_qa_prompt
from token_tracker import get_token_tracker


# ============================================
# Global State
# ============================================

app_state = {
    "vector_store": None,
    "embedding_model": DEFAULT_EMBEDDING_MODEL,
    "conversation_history": {},  # conversation_id -> [(role, content)]
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler - startup and shutdown"""
    # Startup: Load vector store
    print("Loading vector store...")
    try:
        vector_store, metadata = load_vector_store(DEFAULT_EMBEDDING_MODEL)
        app_state["vector_store"] = vector_store
        app_state["embedding_model"] = DEFAULT_EMBEDDING_MODEL
        print(f"Vector store loaded with {len(metadata) if metadata else 0} documents")
    except Exception as e:
        print(f"Failed to load vector store: {e}")
        app_state["vector_store"] = None
    
    yield
    
    # Shutdown: Cleanup if needed
    print("Shutting down...")


# ============================================
# Create FastAPI App
# ============================================

app = FastAPI(
    title="Local RAG API Server",
    description="REST API for RAG document問答 system with hybrid search",
    version="1.0.0",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# Request/Response Models
# ============================================

class ReindexRequest(BaseModel):
    """Request model for reindexing"""
    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, ge=500, le=2000)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=50, le=500)
    embedding_model: str = Field(default=DEFAULT_EMBEDDING_MODEL)


class ChatRequest(BaseModel):
    """Request model for chat"""
    message: str = Field(..., min_length=1, max_length=5000)
    conversation_id: Optional[str] = Field(default=None)
    use_hybrid: bool = Field(default=True)
    use_query_expansion: bool = Field(default=False)
    use_subquestions: bool = Field(default=False)
    model: str = Field(default=DEFAULT_LLM_MODEL)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    num_retrieved: int = Field(default=DEFAULT_NUM_RETRIEVED, ge=1, le=10)


class SourceDocument(BaseModel):
    """Retrieved source document"""
    index: int
    content: str
    doc_name: str
    source: str


class ChatResponse(BaseModel):
    """Chat response model"""
    message: str
    sources: List[SourceDocument]
    conversation_id: str


# ============================================
# Helper Functions
# ============================================

def get_vector_store() -> Chroma:
    """Get current vector store or raise error"""
    if app_state["vector_store"] is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Please upload documents first."
        )
    return app_state["vector_store"]


def format_sources(docs: List[Dict[str, Any]]) -> List[SourceDocument]:
    """Format retrieved documents as source list"""
    sources = []
    for i, doc in enumerate(docs):
        sources.append(SourceDocument(
            index=i + 1,
            content=doc.get("content", ""),
            doc_name=doc.get("doc_name", "Unknown"),
            source=doc.get("source", f"Source {i+1}")
        ))
    return sources


# ============================================
# API Endpoints
# ============================================

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Local RAG API Server",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    vector_store = app_state["vector_store"]
    doc_count = 0
    if vector_store:
        try:
            doc_count = len(vector_store.get()["ids"])
        except:
            doc_count = 0
    
    return {
        "status": "ok",
        "version": "1.0.0",
        "documents_indexed": doc_count,
        "embedding_model": app_state["embedding_model"]
    }


@app.get("/documents")
async def list_documents():
    """List all indexed documents"""
    try:
        metadata = load_documents_metadata()
        return {"documents": metadata}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    chunk_size: int = Form(default=DEFAULT_CHUNK_SIZE),
    chunk_overlap: int = Form(default=DEFAULT_CHUNK_OVERLAP),
    embedding_model: str = Form(default=DEFAULT_EMBEDDING_MODEL)
):
    """
    Upload PDF documents for indexing
    
    - **files**: List of PDF files to upload
    - **chunk_size**: Chunk size for text splitting (default: 1000)
    - **chunk_overlap**: Chunk overlap (default: 200)
    - **embedding_model**: Embedding model name (default: bge-m3)
    """
    # Validate file types
    for file in files:
        if not file.filename.lower().endswith('.pdf'):
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF files are allowed. Got: {file.filename}"
            )
    
    # Check if vector store exists
    if app_state["vector_store"] is None:
        # Create new vector store
        try:
            vector_store = create_vector_store(
                files=files,
                embedding_model_name=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            app_state["vector_store"] = vector_store
            app_state["embedding_model"] = embedding_model
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to create vector store: {str(e)}")
    else:
        # Add to existing vector store
        try:
            add_documents_to_store(
                files=files,
                vector_store=app_state["vector_store"],
                embedding_model_name=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap
            )
            app_state["embedding_model"] = embedding_model
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to add documents: {str(e)}")
    
    # Get updated metadata
    metadata = load_documents_metadata()
    
    return {
        "success": True,
        "message": f"Successfully uploaded {len(files)} document(s)",
        "documents": metadata
    }


@app.post("/reindex")
async def reindex_documents(request: ReindexRequest):
    """
    Reindex all documents with new settings
    
    - **chunk_size**: Chunk size for text splitting (default: 1000)
    - **chunk_overlap**: Chunk overlap (default: 200)
    - **embedding_model**: Embedding model name (default: bge-m3)
    """
    # Check if documents exist
    metadata = load_documents_metadata()
    if not metadata:
        raise HTTPException(
            status_code=400,
            detail="No documents to reindex. Please upload documents first."
        )
    
    # Get existing documents from vector store
    vector_store = app_state["vector_store"]
    if vector_store is None:
        raise HTTPException(
            status_code=400,
            detail="Vector store not initialized. Please upload documents first."
        )
    
    try:
        # Get all existing documents
        all_data = vector_store.get()
        
        if not all_data or not all_data.get("documents"):
            raise HTTPException(status_code=400, detail="No documents found in vector store")
        
        # Delete existing collection
        vector_store.delete_collection()
        
        # Recreate with new settings
        from langchain_core.documents import Document
        
        documents = [
            Document(page_content=doc, metadata=meta)
            for doc, meta in zip(all_data["documents"], all_data["metadatas"])
        ]
        
        embeddings = create_embedding_model(request.embedding_model)
        
        new_vector_store = Chroma.from_documents(
            documents=documents,
            embedding=embeddings,
            collection_name="rag_collection",
            persist_directory=CHROMA_DB_PATH
        )
        
        app_state["vector_store"] = new_vector_store
        app_state["embedding_model"] = request.embedding_model
        
        return {
            "success": True,
            "message": f"Successfully reindexed {len(documents)} chunks",
            "chunk_size": request.chunk_size,
            "chunk_overlap": request.chunk_overlap,
            "embedding_model": request.embedding_model
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reindex failed: {str(e)}")


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """
    Delete a document by ID
    
    - **doc_id**: Document ID to delete
    """
    try:
        remove_documents(
            doc_ids=[doc_id],
            embedding_model_name=app_state["embedding_model"]
        )
        
        # Reload vector store
        vector_store, _ = load_vector_store(app_state["embedding_model"])
        app_state["vector_store"] = vector_store
        
        return {
            "success": True,
            "message": f"Document {doc_id} deleted successfully"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat")
async def chat(request: ChatRequest):
    """
    Chat with RAG system (streaming response)
    
    - **message**: User message
    - **conversation_id**: Optional conversation ID for history
    - **use_hybrid**: Use hybrid search (BM25 + Vector) (default: True)
    - **use_query_expansion**: Enable query expansion (default: False)
    - **use_subquestions**: Enable sub-question generation (default: False)
    - **model**: LLM model name (default: gemma3:12b)
    - **temperature**: LLM temperature (default: 0.7)
    - **num_retrieved**: Number of documents to retrieve (default: 2)
    """
    from langchain_ollama import ChatOllama
    
    # Get vector store
    vector_store = get_vector_store()
    
    # Generate conversation ID if not provided
    conversation_id = request.conversation_id or str(uuid.uuid4())
    
    # Retrieve relevant documents
    try:
        retrieved_docs = retrieve_documents(
            vector_store=vector_store,
            query=request.message,
            use_hybrid=request.use_hybrid,
            num_retrieved=request.num_retrieved,
            use_query_expansion=request.use_query_expansion,
            use_subquestions=request.use_subquestions,
            llm_model=request.model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")
    
    if not retrieved_docs:
        async def empty_response():
            yield "data: 抱歉，文件中沒有找到相關信息。\n\n"
            yield "data: [DONE]\n\n"
        
        return StreamingResponse(
            empty_response(),
            media_type="text/event-stream",
            headers={
                "X-Conversation-ID": conversation_id,
                "Cache-Control": "no-cache"
            }
        )
    
    # Format context
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        content = doc.get("content", "")
        doc_name = doc.get("doc_name", f"Document {i+1}")
        context_parts.append(f"[Source {i+1}]({doc_name}):\n{content}")
    context = "\n\n".join(context_parts)
    
    # Create LLM
    llm = ChatOllama(
        model=request.model,
        temperature=request.temperature,
        stream=True
    )
    
    # Get prompt template
    prompt = get_qa_prompt()
    
    # Generate streaming response
    tracker = get_token_tracker()
    full_response = ""
    
    async def generate():
        nonlocal full_response
        try:
            from langchain_core.runnables import RunnablePassthrough
            from langchain_core.output_parsers import StrOutputParser
            
            chain = (
                {"context": lambda x: context, "question": RunnablePassthrough()}
                | prompt
                | llm
                | StrOutputParser()
            )
            
            for chunk in chain.stream(request.message):
                full_response += chunk
                yield f"data: {chunk}\n\n"
            
            # Save to history
            if conversation_id not in app_state["conversation_history"]:
                app_state["conversation_history"][conversation_id] = []
            
            app_state["conversation_history"][conversation_id].append(
                ("user", request.message)
            )
            app_state["conversation_history"][conversation_id].append(
                ("assistant", full_response)
            )
            
            # Keep history limited to last 10 exchanges
            if len(app_state["conversation_history"][conversation_id]) > 20:
                app_state["conversation_history"][conversation_id] = \
                    app_state["conversation_history"][conversation_id][-20:]
            
            # Record token usage
            tracker.record_usage(
                conversation_id=conversation_id,
                model=request.model,
                query=request.message,
                context=context,
                response=full_response,
                context_length=len(retrieved_docs)
            )
            
            yield "data: [DONE]\n\n"
            
        except Exception as e:
            yield f"data: [ERROR] {str(e)}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "X-Conversation-ID": conversation_id,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive"
        }
    )


@app.post("/chat/non-stream")
async def chat_non_stream(request: ChatRequest):
    """
    Chat with RAG system (non-streaming response)
    
    Same parameters as /chat but returns a single JSON response
    """
    from langchain_ollama import ChatOllama
    from langchain_core.runnables import RunnablePassthrough
    from langchain_core.output_parsers import StrOutputParser
    
    # Get vector store
    vector_store = get_vector_store()
    
    # Generate conversation ID if not provided
    conversation_id = request.conversation_id or str(uuid.uuid4())
    
    # Retrieve relevant documents
    try:
        retrieved_docs = retrieve_documents(
            vector_store=vector_store,
            query=request.message,
            use_hybrid=request.use_hybrid,
            num_retrieved=request.num_retrieved,
            use_query_expansion=request.use_query_expansion,
            use_subquestions=request.use_subquestions,
            llm_model=request.model
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")
    
    if not retrieved_docs:
        return {
            "message": "抱歉，文件中沒有找到相關信息。",
            "sources": [],
            "conversation_id": conversation_id
        }
    
    # Format context
    context_parts = []
    for i, doc in enumerate(retrieved_docs):
        content = doc.get("content", "")
        doc_name = doc.get("doc_name", f"Document {i+1}")
        context_parts.append(f"[Source {i+1}]({doc_name}):\n{content}")
    context = "\n\n".join(context_parts)
    
    # Create LLM
    llm = ChatOllama(
        model=request.model,
        temperature=request.temperature,
        stream=False
    )
    
    # Get prompt template
    prompt = get_qa_prompt()
    
    # Build chain
    chain = (
        {"context": lambda x: context, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    # Get response
    try:
        response = chain.invoke(request.message)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
    
    # Save to history
    if conversation_id not in app_state["conversation_history"]:
        app_state["conversation_history"][conversation_id] = []
    
    app_state["conversation_history"][conversation_id].append(
        ("user", request.message)
    )
    app_state["conversation_history"][conversation_id].append(
        ("assistant", response)
    )
    
    # Keep history limited
    if len(app_state["conversation_history"][conversation_id]) > 20:
        app_state["conversation_history"][conversation_id] = \
            app_state["conversation_history"][conversation_id][-20:]
    
    # Record token usage
    tracker = get_token_tracker()
    tracker.record_usage(
        conversation_id=conversation_id,
        model=request.model,
        query=request.message,
        context=context,
        response=response,
        context_length=len(retrieved_docs)
    )
    
    return ChatResponse(
        message=response,
        sources=format_sources(retrieved_docs),
        conversation_id=conversation_id
    )


@app.delete("/conversation/{conversation_id}")
async def clear_conversation(conversation_id: str):
    """Clear conversation history"""
    if conversation_id in app_state["conversation_history"]:
        del app_state["conversation_history"][conversation_id]
        return {"success": True, "message": f"Conversation {conversation_id} cleared"}
    return {"success": False, "message": "Conversation not found"}


# ============================================
# Token Usage Endpoints
# ============================================

@app.get("/usage")
async def get_total_usage():
    """
    Get total token usage statistics
    
    Returns overall token usage across all requests.
    """
    tracker = get_token_tracker()
    return tracker.get_total_stats()


@app.get("/usage/daily")
async def get_daily_usage(days: int = Query(default=7, ge=1, le=30)):
    """
    Get daily token usage statistics
    
    - **days**: Number of days to include (default: 7, max: 30)
    """
    tracker = get_token_tracker()
    stats = tracker.get_daily_stats(days)
    return {"daily_stats": [asdict(s) for s in stats]}


@app.get("/usage/models")
async def get_model_usage():
    """
    Get per-model token usage statistics
    
    Returns token usage breakdown by LLM model.
    """
    tracker = get_token_tracker()
    stats = tracker.get_model_stats()
    return {"model_stats": [asdict(s) for s in stats]}


@app.get("/usage/conversation/{conversation_id}")
async def get_conversation_usage(conversation_id: str):
    """
    Get token usage for a specific conversation
    
    - **conversation_id**: Conversation identifier
    """
    tracker = get_token_tracker()
    return tracker.get_conversation_stats(conversation_id)


@app.get("/usage/recent")
async def get_recent_usage(limit: int = Query(default=10, ge=1, le=100)):
    """
    Get recent token usage records
    
    - **limit**: Number of recent records to return (default: 10, max: 100)
    """
    tracker = get_token_tracker()
    recent = tracker.get_recent_usage(limit)
    return {"recent_usage": [asdict(r) for r in recent]}


@app.delete("/usage")
async def clear_usage():
    """
    Clear all token usage statistics
    """
    tracker = get_token_tracker()
    tracker.clear_stats()
    return {"success": True, "message": "Token usage statistics cleared"}


# ============================================
# Run Server (for development)
# ============================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
