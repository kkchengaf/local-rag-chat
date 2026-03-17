"""
Configuration module for RAG application.

Contains all configuration constants and settings.
"""

import os
from pathlib import Path

# ============================================
# Vector Database Configuration
# ============================================

CHROMA_DB_PATH = os.path.join(os.getcwd(), "chroma_db")
METADATA_FILE = os.path.join(CHROMA_DB_PATH, "documents_metadata.json")

# ============================================
# Model Configuration
# ============================================

# Default LLM models
DEFAULT_LLM_MODEL = "gemma3:12b"
LLM_MODEL_OPTIONS = [
    "gemma3:12b",
    "qwen3.5:9b",
]

# Default embedding models
DEFAULT_EMBEDDING_MODEL = "bge-m3"
EMBEDDING_MODEL_OPTIONS = [
    "bge-m3",
    "qwen3-embedding:0.6b"
]

# ============================================
# Document Processing Configuration
# ============================================

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 200
CHUNK_SIZE_RANGE = (500, 2000)
CHUNK_OVERLAP_RANGE = (50, 500)

# ============================================
# Retrieval Configuration
# ============================================

DEFAULT_NUM_RETRIEVED = 2
NUM_RETRIEVED_RANGE = (1, 10)

# Hybrid Search Configuration
DEFAULT_RRF_K = 60
RRF_K_RANGE = (10, 100)

# ============================================
# Query Processing Configuration
# ============================================

DEFAULT_MAX_SUBQUESTIONS = 2
MAX_SUBQUESTIONS_RANGE = (1, 5)

# ============================================
# Application Configuration
# ============================================

APP_TITLE = "本地 RAG 文檔問答助手"
APP_ICON = "📚"
APP_LAYOUT = "wide"

# ============================================
# File Configuration
# ============================================

ALLOWED_FILE_TYPES = ["pdf"]
MAX_FILE_SIZE_MB = 50
