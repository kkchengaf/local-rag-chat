"""
Main script for testing RAG retrieval.

This script demonstrates the use of hybrid retrieval and query processing.
"""

import sys

# Import from new modules
from config import DEFAULT_EMBEDDING_MODEL
from document_processor import load_vector_store
from hybrid_retriever import create_hybrid_retriever
from rag_chain import retrieve_documents


def main():
    # Load vector store
    vector_store, metadata = load_vector_store(DEFAULT_EMBEDDING_MODEL)

    if vector_store is None:
        print("❌ No vector store found. Please build the index first.")
        sys.exit(1)

    print(f"📚 Loaded {vector_store._collection.count()} documents from vector store")

    # Create hybrid retriever
    hybrid_retriever = create_hybrid_retriever(vector_store, k=5)

    # Test queries
    queries = [    
        "中國的一切權力屬於?",
        "基本法有多少條?",
        "香港的行政長官由誰選舉產生?",
        "城市的土地屬於誰所有?",
        "中國的行政區域劃分",
        "全國人大代表如何產生?",
    ]

    print("\n" + "="*50)
    print("Testing Hybrid Retrieval")
    print("="*50)

    for query in queries:
        print(f"\n問題: {query}")
        print("-" * 30)
        
        # Use hybrid retriever
        retrieved_docs = hybrid_retriever.get_relevant_documents(query)

        print(f"檢索到 {len(retrieved_docs)} 個相關文檔：")
        for i, doc in enumerate(retrieved_docs):
            content_preview = doc.page_content[:50] + "..." + doc.page_content[-50:] if len(doc.page_content) > 100 else doc.page_content
            print(f"  {i+1}. {content_preview}")


if __name__ == "__main__":
    main()
