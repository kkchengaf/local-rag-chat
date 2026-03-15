"""
Hybrid Search Retriever Module

Combines BM25 (sparse retrieval) with Vector Search (dense retrieval)
using Reciprocal Rank Fusion (RRF) for improved ranking.

This approach:
- BM25: Good for keyword matching and exact term queries
- Vector Search: Good for semantic similarity and concept matching
- RRF: Combines rankings from both methods for robust results
"""

import numpy as np
from typing import List, Optional, Tuple, Type, Dict, Any
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_core.retrievers import BaseRetriever
from pydantic import BaseModel, Field, field_validator
from rank_bm25 import BM25Okapi


class HybridRetriever(BaseRetriever, BaseModel):
    """
    Hybrid Retriever combining BM25 and Vector Search using RRF.
    
    Args:
        vector_store: Chroma vector store
        k: Number of documents to retrieve
        rrf_k: RRF parameter (default: 60, higher = more weight to lower ranks)
    """
    
    vector_store: VectorStore = Field(exclude=True)
    k: int = Field(default=5)
    rrf_k: int = Field(default=60)
    
    # Non-Pydantic fields (instance attributes)
    bm25: Any = Field(default=None, exclude=True)
    doc_id_to_content: Dict = Field(default_factory=dict, exclude=True)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        # Initialize BM25 retriever
        self._init_bm25()
    
    def _init_bm25(self):
        """Initialize BM25 retriever from vector store documents."""
        # Get all documents from vector store
        all_data = self.vector_store.get()
        
        if not all_data or not all_data.get("documents"):
            self.bm25 = None
            self.doc_id_to_content = {}
            return
        
        documents = all_data["documents"]
        ids = all_data["ids"]
        
        # Create mapping from index to document content and metadata
        # Use the actual Chroma IDs
        self.doc_id_to_content = {
            ids[i]: {
                "page_content": documents[i],
                "metadata": all_data["metadatas"][i] if all_data.get("metadatas") else {}
            }
            for i in range(len(ids))
        }
        
        # Tokenize documents for BM25
        # Using simple whitespace tokenization for Chinese text
        tokenized_docs = [self._tokenize(doc) for doc in documents]
        
        # Initialize BM25
        self.bm25 = BM25Okapi(tokenized_docs)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        Tokenize text for BM25.
        For Chinese, we use character-level n-grams as a simple approach.
        """
        # Simple tokenization: split by whitespace and punctuation
        # For better Chinese support, consider using jieba or other tokenizers
        tokens = []
        current_token = ""
        
        for char in text:
            # Chinese character or CJK
            if '\u4e00' <= char <= '\u9fff':
                if current_token:
                    tokens.append(current_token)
                    current_token = ""
                tokens.append(char)
            elif char.isspace() or char in '。，、！？；：""''（）【】《》,.!?;:"\'()[]':
                if current_token:
                    tokens.append(current_token)
                    current_token = ""
            else:
                current_token += char
        
        if current_token:
            tokens.append(current_token)
        
        # Filter out very short tokens and normalize
        tokens = [t.lower() for t in tokens if len(t) > 0]
        
        return tokens
    
    def _bm25_search(self, query: str, k: int) -> List[Tuple[str, float]]:
        """
        Perform BM25 search and return top-k document IDs with scores.
        
        Returns:
            List of (index, score) tuples using array indices
        """
        if self.bm25 is None:
            return []
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top-k indices
        top_indices = np.argsort(scores)[::-1][:k]
        
        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                results.append((idx, scores[idx]))
        
        return results
    
    def _vector_search(self, query: str, k: int) -> List[Tuple[int, float]]:
        """
        Perform vector search and return top-k documents with scores.
        
        Returns:
            List of (index, score) tuples using array indices
        """
        # Get more documents for better fusion
        fetch_k = k * 3
        
        # Use similarity_search_with_score
        try:
            docs_with_scores = self.vector_store.similarity_search_with_score(
                query, 
                k=fetch_k
            )
            
            results = []
            all_ids = list(self.doc_id_to_content.keys())
            
            for doc, score in docs_with_scores:
                # Find the index by matching content
                doc_idx = None
                for idx, (chroma_id, content) in enumerate(self.doc_id_to_content.items()):
                    if content["page_content"] == doc.page_content:
                        doc_idx = idx
                        break
                
                if doc_idx is None:
                    continue
                
                # Convert distance to similarity score
                similarity = 1 / (1 + score)
                results.append((doc_idx, similarity))
            
            return results
        except Exception as e:
            print(f"Vector search error: {e}")
            return []
    
    def _reciprocal_rank_fusion(
        self, 
        ranked_lists: List[List[Tuple[str, float]]]
    ) -> List[Tuple[str, float]]:
        """
        Combine multiple ranked lists using Reciprocal Rank Fusion.
        
        RRF Score = sum(1 / (k + rank)) for each list
        
        Args:
            ranked_lists: List of ranked lists, each containing (doc_id, score) tuples
            
        Returns:
            Combined ranked list
        """
        rrf_scores = {}
        
        for ranked_list in ranked_lists:
            for rank, (doc_id, original_score) in enumerate(ranked_list, start=1):
                if doc_id not in rrf_scores:
                    rrf_scores[doc_id] = 0.0
                
                # RRF formula
                rrf_scores[doc_id] += 1.0 / (self.rrf_k + rank)
        
        # Sort by RRF score (descending)
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_docs
    
    def _get_relevant_documents(
        self, 
        query: str, 
        *args, 
        **kwargs
    ) -> List[Document]:
        """
        LangChain BaseRetriever required method.
        """
        return self.get_relevant_documents(query)

    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        Retrieve relevant documents using hybrid search.
        
        Args:
            query: The search query
            
        Returns:
            List of relevant Documents
        """
        # Get results from both methods using indices
        bm25_results = self._bm25_search(query, self.k * 2)
        vector_results = self._vector_search(query, self.k * 2)
        
        # Combine using RRF
        combined_results = self._reciprocal_rank_fusion([bm25_results, vector_results])
        
        # Get top-k indices
        top_indices = [idx for idx, _ in combined_results[:self.k]]
        
        # Get all IDs in order
        all_ids = list(self.doc_id_to_content.keys())
        
        # Convert indices to Chroma IDs
        final_chroma_ids = [all_ids[idx] for idx in top_indices if 0 <= idx < len(all_ids)]
        
        print(f"BM25: {len(bm25_results)}, Vector: {len(vector_results)}, Combined: {len(combined_results)}, Top indices: {top_indices}, Final IDs: {final_chroma_ids}")
        
        # Retrieve full documents
        if final_chroma_ids:
            try:
                retrieved_docs = self.vector_store.get(ids=final_chroma_ids)
                
                documents = []
                for i, doc_id in enumerate(retrieved_docs["ids"]):
                    documents.append(Document(
                        page_content=retrieved_docs["documents"][i],
                        metadata=retrieved_docs["metadatas"][i] if retrieved_docs.get("metadatas") else {}
                    ))
                
                return documents
            except Exception as e:
                # Fallback to vector search only
                print(f"Hybrid retrieval error, falling back to vector: {e}")
                return self.vector_store.similarity_search(query, k=self.k)
        
        # Fallback to vector search
        return self.vector_store.similarity_search(query, k=self.k)


def create_hybrid_retriever(
    vector_store: VectorStore,
    k: int = 5,
    rrf_k: int = 60
) -> HybridRetriever:
    """
    Factory function to create a hybrid retriever.
    
    Args:
        vector_store: Chroma vector store
        k: Number of documents to retrieve
        rrf_k: RRF parameter
        
    Returns:
        HybridRetriever instance
    """
    return HybridRetriever(
        vector_store=vector_store,
        k=k,
        rrf_k=rrf_k
    )


def get_hybrid_retriever_configs() -> dict:
    """
    Get available configuration options for hybrid retriever.
    
    Returns:
        Dictionary of configuration options
    """
    return {
        "k": {
            "type": "int",
            "default": 5,
            "range": (1, 20),
            "description": "Number of documents to retrieve"
        },
        "rrf_k": {
            "type": "int", 
            "default": 60,
            "range": (10, 100),
            "description": "RRF parameter - higher values give more weight to lower ranks"
        },
        "weight_vector": {
            "type": "float",
            "default": 0.5,
            "range": (0.0, 1.0),
            "description": "Weight for vector search (BM25 gets 1 - weight)"
        }
    }
