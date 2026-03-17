"""
Prompt templates module.

Contains all prompt templates used in the RAG system.
"""

from langchain_core.prompts import ChatPromptTemplate


# ============================================
# Main QA Prompt
# ============================================

QA_TEMPLATE = """你是一個專業的文檔問答助手。請根據以下提供的上下文 (Context) 回答用戶的問題。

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

QA_PROMPT = ChatPromptTemplate.from_template(QA_TEMPLATE)


# ============================================
# Query Expansion Prompt
# ============================================

QUERY_EXPANSION_TEMPLATE = """你是一個查詢擴展助手。用戶的問題可能缺少主語、使用縮寫或口語化表達。
請將用戶的問題重新表述為完整、明確的問題。

規則：
1. 如果問題已經完整明確，直接返回原問題
2. 如果缺少主語，根據上下文推斷並補充
3. 如果使用口語/縮寫，翻譯成正式表達
4. 只返回重新表述後的問題，不要解釋

用戶問題：「{query}」

重新表述："""

QUERY_EXPANSION_PROMPT = ChatPromptTemplate.from_template(QUERY_EXPANSION_TEMPLATE)


# ============================================
# Sub-question Generation Prompt
# ============================================

SUBQUESTION_TEMPLATE = """你是一個問題分解助手。將複雜問題分解為多個簡單、具體的子問題。

規則：
1. 每個子問題應該是獨立的，可以單獨檢索文檔
2. 子問題應該涵蓋原問題的不同方面
3. 如果問題已經很簡單，返回原問題作為唯一子問題
4. 用中文回答
5. 每個問題一行

用戶問題：「{query}」

子問題（用中文，用逗號分隔）："""

SUBQUESTION_PROMPT = ChatPromptTemplate.from_template(SUBQUESTION_TEMPLATE)


# ============================================
# Summary Prompt (for long contexts)
# ============================================

SUMMARY_TEMPLATE = """你是一個文檔摘要助手。請根據以下文檔內容，產生一個簡潔的摘要。

要求：
1. 摘要應該涵蓋文檔的主要內容
2. 使用繁體中文
3. 保持簡潔

文檔內容：
{documents}

摘要："""

SUMMARY_PROMPT = ChatPromptTemplate.from_template(SUMMARY_TEMPLATE)


# ============================================
# Helper Functions
# ============================================

def get_qa_prompt() -> ChatPromptTemplate:
    """取得 QA prompt"""
    return QA_PROMPT


def get_query_expansion_prompt() -> ChatPromptTemplate:
    """取得查詢擴展 prompt"""
    return QUERY_EXPANSION_PROMPT


def get_subquestion_prompt() -> ChatPromptTemplate:
    """取得子問題生成 prompt"""
    return SUBQUESTION_PROMPT


def get_summary_prompt() -> ChatPromptTemplate:
    """取得摘要 prompt"""
    return SUMMARY_PROMPT
