# Multi-PDFs_ChatApp_AI-Assistant

Chat seamlessly with Multiple PDFs using **Langchain**, **Mistral AI**, **HuggingFace Embeddings** & **In-Memory Vector DB** with Seamless **Streamlit Deployment**. Get instant, accurate responses from the awesome **Mistral-Small Language Model**. 📚💬

**Transform your PDF experience now!** 🔥✨

---

## 📝 Description

The app allows users to upload multiple PDF documents, extract text information from them, and leverage advanced AI to answer questions about the content. Users can then engage in **real-time conversations** with the chatbot, getting instant and accurate responses from their document collections.

---

## ✨ Key Features

### 1.  **Multi-PDF Upload & Processing**
### 2.  **Smart Memory & Context Management**
### 3.  **Advanced Semantic Search**
### 4.  **Intelligent AI Responses**
### 5.  **Comprehensive PDF Analytics**


---

## 🏗️ Architecture

```
User Input (Web UI)
        ↓
   Flask API
        ↓
   PDF Processing
        ↓
   Text Splitting
        ↓
   Embeddings (HuggingFace)
        ↓
   Vector Store (In-Memory)
        ↓
   Retrieval (Top-K)
        ↓
   LLM Processing (Mistral)
        ↓
   Response + Sources
```

---

## 💡 How It Works

### 1. **PDF Upload & Extraction**
User uploads PDF files → PyPDFium2 extracts text → Content is stored

### 2. **Text Processing**
Long documents → Split into chunks (1000 chars) → Maintains context overlap

### 3. **Embedding Generation**
Each chunk → Converted to dense vectors → Using HuggingFace embeddings

### 4. **Vector Store Creation**
All vectors → Indexed in in-memory store → Ready for fast retrieval

### 5. **User Question**
User asks question → Converted to vector → Semantic similarity search

### 6. **Context Retrieval**
Top-5 similar chunks → Retrieved from vector store → Combined into context

### 7. **Answer Generation**
Context + Question → Sent to Mistral AI → LLM generates answer

### 8. **Response Display**
Answer + Sources → Formatted beautifully → Shown in chat interface

---

## 🎬 Getting Started

1. **Install** - `pip install -r requirements.txt`
2. **Configure** - Create `.env` with API keys
3. **Run** - `streamlit run app.py`
4. **Upload** - Add your PDF files
5. **Chat** - Ask questions and get answers!

**That's it! You're ready to go!** 🚀

---
