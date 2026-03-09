# 本地 RAG 文檔問答系統

這是 AI Engineer 學習路上的第二個實戰專案。我們將實現一個基於本地 LLM 的文檔問答系統，讓你可以上傳 PDF 文件並進行智能問答。

## 專案概述

**目標**：上傳 PDF/XML 文檔，基於內容進行問答

**技術棧**：
- **前端**：Streamlit (互動式 Web 介面)
- **LLM**：Ollama (本地運行)
- **RAG Pipeline**：LangChain
- **向量資料庫**：ChromaDB
- **Embeddings**：Ollama Embeddings

## 專案結構

```
local-rag-chat/
├── app.py                 # Streamlit 主程式
├── requirements.txt       # Python 依賴清單
├── .gitignore            # Git 忽略設定
├── README.md             # 說明文檔
├── data/                 # 存放上傳的 PDF 文檔
└── docs/                 # 專案文檔
```

## 前置要求

### 1. 安裝 Ollama

Ollama 是一個讓你可以在本地運行大型語言模型的工具。

**macOS / Linux:**
```bash
# 安裝 Ollama
curl -fsSL https://ollama.com/install.sh | sh

# 啟動服務
ollama serve
```

**Windows:**
- 從 https://ollama.com/download/windows 下載安裝
- 安裝完成後自動啟動服務

### 2. 下載 LLM 模型

根據你的電腦配置，選擇適合的模型：

```bash
# 輕量模型 (推薦用於學習，2GB)
ollama pull gemma2:2b

# 或者更小的模型
ollama pull llama3.2:1b

# 或者 mistral (較平衡)
ollama pull mistral
```

### 3. 下載 Embedding 模型 (可選)

用於將文本轉換為向量：

```bash
# 這是專門用於向量化的高效模型
ollama pull nomic-embed-text
```

### 4. 確認模型已安裝

```bash
ollama list
```

應該能看到類似輸出：
```
NAME                ID          SIZE      MODIFIED
gemma2:2b           xxx...      4.7GB     ...
nomic-embed-text    xxx...      274MB     ...
```

## 快速開始

### 步驟 1：複製專案

```bash
cd /path/to/your/projects
git clone <your-repo-url> local-rag-chat
cd local-rag-chat
```

### 步驟 2：建立虛擬環境

```bash
# 建立 venv
python -m venv venv

# 啟動虛擬環境
# macOS / Linux
source venv/bin/activate

# Windows (PowerShell)
venv\Scripts\Activate.ps1

# Windows (命令提示字元)
venv\Scripts\activate.bat
```

### 步驟 3：安裝依賴

```bash
pip install -r requirements.txt
```

### 步驟 4：啟動 Ollama 服務

確保在另一個終端機視窗執行：

```bash
ollama serve
```

### 步驟 5：啟動應用程式

```bash
streamlit run app.py
```

瀏覽器會自動打開 http://localhost:8501

## 使用教學

### 1. 首次使用流程

1. **打開應用**：訪問 http://localhost:8501
2. **選擇模型**：在左側側邊欄選擇 LLM 模型
3. **上傳 PDF**：點擊「選擇文件」上傳你的 PDF 文檔
4. **等待索引**：系統會自動讀取並建立向量索引
5. **開始問答**：在底部輸入框提問

### 2. 問答範例

假設你上傳了一份關於 Python 程式設計的書籍，你可以問：

- 「這本書的主要内容是什麼？」
- 「Python 的變數是如何定義的？」
- 「請舉例說明函數的使用方法」

### 3. 參數調整

在側邊欄可以調整以下參數：

| 參數 | 說明 | 建議值 |
|------|------|--------|
| Chunk Size | 每個文本塊的大小 | 1000 |
| Chunk Overlap | 文本塊之間的重疊 | 200 |
| 檢索文檔數 | 每次問答檢索的文檔數 | 4 |
| Temperature | 生成創造性 (0-1) | 0.3 |

## RAG 流程說明

### 什麼是 RAG？

RAG (Retrieval-Augmented Generation) 是一種讓 AI 能夠回答特定文檔內容的技術。

### 本專案的 RAG 流程

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   PDF 文件   │ ──→ │  文本切分   │ ──→ │   向量化    │
└─────────────┘     └─────────────┘     └─────────────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   生成回答   │ ←── │  Prompt 組裝 │ ←── │  相似度檢索  │
└─────────────┘     └─────────────┘     └─────────────┘
```

1. **Ingestion (攝取)**：使用 PyPDFLoader 讀取 PDF
2. **Splitting (切分)**：使用 RecursiveCharacterTextSplitter 將長文本切分成小塊
3. **Embedding (向量化)**：使用 Ollama 將文本轉為向量
4. **Retrieval (檢索)**：根據用戶問題檢索相關文檔
5. **Generation (生成)**：將檢索到的內容注入 Prompt，讓 LLM 生成答案

## Git 管理

### 初始化 Git

```bash
# 初始化
git init

# 添加所有檔案
git add .

# 首次提交
git commit -m "Initial commit: RAG 文檔問答系統基本結構"

# 添加遠端 (如果有)
git remote add origin <your-github-url>

# 推送到遠端
git push -u origin main
```

### 提交規範

建議的提交訊息格式：

```
feat: 新增對話歷史記錄功能
fix: 修復大文件上傳時的記憶體問題
docs: 更新使用說明
chore: 更新依賴版本
```

## 常見問題

### Q1: 連接 Ollama 失敗

**錯誤**：`ConnectionRefusedError`

**解決**：
1. 確認 Ollama 服務正在運行：`ollama serve`
2. 確認端口正確（預設 11434）

### Q2: 上傳大文件很慢

**解決**：
1. 將 PDF 頁數控制在 200 頁以內
2. 減小 Chunk Size

### Q3: 回答品質不佳

**解決**：
1. 嘗試不同的模型
2. 調整 Temperature 參數
3. 增加檢索文檔數

### Q4: 模型下載失敗

**解決**：
1. 檢查網路連接
2. 嘗試使用代理
3. 使用較小的模型

## 學習要點

完成這個專案後，請確保你理解以下概念：

### 1. RAG 的核心原理
- 為什麼需要向量檢索？
- 如何將文本轉為向量？
- 為什麼要切分文本？

### 2. LangChain 的組件
- Document Loaders
- Text Splitters
- Embeddings
- Vector Stores
- Chains

### 3. Prompt Engineering
- 如何設計有效的問答 Prompt？
- 上下文注入的原理？

## 進階挑戰

完成基礎功能後，可以嘗試：

1. **多文檔問答**：支援同時上傳多個 PDF
2. **對話歷史**：支援多輪對話上下文
3. **來源引用**：顯示回答依據的原文
4. **對話摘要**：使用 LLM 總結對話內容
5. **Web 搜尋**：結合 Web 搜尋結果

## 參考資源

- [LangChain 官方文檔](https://python.langchain.com/)
- [Ollama 官方網站](https://ollama.com/)
- [Streamlit 官方文檔](https://docs.streamlit.io/)
- [ChromaDB 官方文檔](https://docs.trychroma.com/)
- [LangChain RAG 教程](https://python.langchain.com/docs/tutorials/rag/)

## 授權

本專案僅供學習使用。
