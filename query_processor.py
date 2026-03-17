"""
Query Processor Module

Handles ambiguous/incomplete user queries by:
1. Query Expansion - Expand ambiguous terms using LLM
2. Sub-question Generation - Break down complex queries
3. Multi-query Retrieval - Retrieve for all expanded queries

This helps the RAG system handle:
- Missing subjects (e.g., "it" without context)
- Slang/abbreviations
- Vague queries
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field


class QueryProcessor(BaseRetriever, BaseModel):
    """
    Processes ambiguous user queries to improve retrieval.
    """
    
    llm: Any = Field(default=None, exclude=True)
    retriever: Any = Field(default=None, exclude=True)
    enable_expansion: bool = Field(default=True)
    enable_subquestions: bool = Field(default=True)
    max_subquestions: int = Field(default=3)
    
    # Non-Pydantic fields (initialized in __init__)
    expansion_chain: Any = Field(default=None, exclude=True)
    subquestion_chain: Any = Field(default=None, exclude=True)
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, **data):
        super().__init__(**data)
        # Extract parameters from data
        self.llm = data.get('llm')
        self.retriever = data.get('retriever')
        self.enable_expansion = data.get('enable_expansion', True)
        self.enable_subquestions = data.get('enable_subquestions', True)
        self.max_subquestions = data.get('max_subquestions', 3)
        
        # Initialize prompts
        self._init_prompts()
    
    def _init_prompts(self):
        """Initialize the prompt templates and chains."""
        # Prompt for query expansion
        expansion_prompt = ChatPromptTemplate.from_template(
            """你是一個查詢擴展助手。用戶的問題可能缺少主語、使用縮寫或口語化表達。
            請將用戶的問題重新表述為完整、明確的問題。
            
            規則：
            1. 如果問題已經完整明確，直接返回原問題
            2. 如果缺少主語，根據上下文推斷並補充
            3. 如果使用口語/縮寫，翻譯成正式表達
            4. 只返回重新表述後的問題，不要解釋
            
            用戶問題：「{query}」
            
            重新表述："""
        )
        
        # Prompt for sub-question generation
        subquestion_prompt = ChatPromptTemplate.from_template(
            """你是一個問題分解助手。將複雜問題分解為多個簡單、具體的子問題。
            
            規則：
            1. 每個子問題應該是獨立的，可以單獨檢索文檔
            2. 子問題應該涵蓋原問題的不同方面
            3. 如果問題已經很簡單，返回原問題作為唯一子問題
            4. 用中文回答
            5. 每個問題一行
            
            用戶問題：「{query}」
            
            子問題（用中文，用逗號分隔）："""
        )
        
        self.expansion_chain = expansion_prompt | self.llm | StrOutputParser()
        self.subquestion_chain = subquestion_prompt | self.llm | StrOutputParser()
    
    def expand_query(self, query: str) -> str:
        """
        Expand/rewrite the query to be more explicit.
        
        Args:
            query: Original user query
            
        Returns:
            Expanded query
        """
        if not self.enable_expansion:
            return query
        
        try:
            expanded = self.expansion_chain.invoke({"query": query}).strip()
            print(f"Query expanded: '{query}' -> '{expanded}'")
            return expanded if expanded else query
        except Exception as e:
            print(f"Query expansion failed: {e}")
            return query
    
    def generate_subquestions(self, query: str) -> List[str]:
        """
        Generate sub-questions from the original query.
        
        Args:
            query: User query
            
        Returns:
            List of sub-questions
        """
        if not self.enable_subquestions:
            return [query]
        
        try:
            result = self.subquestion_chain.invoke({"query": query}).strip()
            
            # Parse the result - split by newlines or commas
            subquestions = []
            for line in result.split('\n'):
                line = line.strip()
                # Remove numbering like "1.", "2." or "•"
                line = line.lstrip('0123456789.).). ')
                line = line.lstrip('•○●◦')
                if line:
                    subquestions.append(line)
            
            # Limit to max_subquestions
            subquestions = subquestions[:self.max_subquestions]
            
            print(f"Generated {len(subquestions)} sub-questions: {subquestions}")
            return subquestions if subquestions else [query]
        except Exception as e:
            print(f"Sub-question generation failed: {e}")
            return [query]
    
    def _get_relevant_documents(self, query: str, *args, **kwargs) -> List[Document]:
        """Required by BaseRetriever."""
        return self.retrieve_with_query_processing(query)
    
    def retrieve_with_query_processing(
        self, 
        query: str,
        k: int = 5
    ) -> List[Document]:
        """
        Retrieve documents using query processing.
        
        Process:
        1. Expand the query
        2. Generate sub-questions
        3. Retrieve for all queries
        4. Combine and dedupe results
        
        Args:
            query: User query
            k: Number of documents to retrieve per query
            
        Returns:
            List of relevant documents
        """
        # Step 1: Expand the query
        expanded_query = self.expand_query(query)
        
        # Step 2: Generate sub-questions
        subquestions = self.generate_subquestions(expanded_query)
        
        # Step 3: Retrieve for all queries
        all_docs = []
        all_scores = {}  # For score fusion
        
        queries_to_search = list(set([query, expanded_query] + subquestions))
        
        for q in queries_to_search:
            try:
                docs = self.retriever.invoke(q)
                for i, doc in enumerate(docs):
                    # Create a unique key for each document
                    doc_key = doc.page_content[:100]  # Use content as key
                    
                    # Add to results
                    if doc_key not in all_scores:
                        all_scores[doc_key] = {
                            'doc': doc,
                            'score': 0,
                            'count': 0
                        }
                    
                    # Score based on position (higher = better)
                    all_scores[doc_key]['score'] += 1.0 / (i + 1)
                    all_scores[doc_key]['count'] += 1
                    
            except Exception as e:
                print(f"Retrieval failed for query '{q}': {e}")
                continue
        
        # Step 4: Sort by combined score
        sorted_docs = sorted(
            all_scores.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        # Return top-k documents
        result = [item['doc'] for item in sorted_docs[:k]]
        
        print(f"Query processing: {len(queries_to_search)} queries, {len(result)} final docs")
        
        return result


def create_query_processor(
    llm: Any,
    retriever: Any,
    enable_expansion: bool = True,
    enable_subquestions: bool = True,
    max_subquestions: int = 3
) -> QueryProcessor:
    """
    Factory function to create a query processor.
    
    Args:
        llm: LLM for query rewriting
        retriever: The retriever to use
        enable_expansion: Enable query expansion
        enable_subquestions: Enable sub-question generation
        max_subquestions: Maximum sub-questions
        
    Returns:
        QueryProcessor instance
    """
    return QueryProcessor(
        llm=llm,
        retriever=retriever,
        enable_expansion=enable_expansion,
        enable_subquestions=enable_subquestions,
        max_subquestions=max_subquestions
    )
