# Conversational RAG Chatbot using LangChain and Groq

## Project Overview

This project implements a Conversational Retrieval-Augmented Generation (RAG) chatbot using LangChain, Groq LLM, HuggingFace embeddings, and FAISS.

The chatbot answers questions based on external documents and maintains conversation history to understand follow-up questions.

## Features

- Document loading (TXT)
- Text splitting and chunking
- HuggingFace sentence embeddings
- FAISS vector database
- Semantic similarity search
- Groq-powered LLM responses
- Conversational message history
- Context-aware follow-up questions
- Conversation history trimming
- Document-based answers with unknown-answer handling

## Technologies Used

- Python
- LangChain
- Groq API
- HuggingFace
- Sentence Transformers
- FAISS
- python-dotenv

## Project Structure

```text
Conversational_RAG_Chatbot/
│
├── chatbot/
│   ├── task1_load_documents.py
│   ├── task2_text_splitting.py
│   ├── task3_embeddings.py
│   ├── task4_vector_database.py
│   ├── task5_conversational_prompt.py
│   ├── task6_rag_chain.py
│   ├── task7_chat_history.py
│   ├── task8_history_trimming.py
│   ├── task9_followup_questions.py
│   └── final_chatbot.py
│
├── data/
│   └── genai_guide.txt
│
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Conversational_RAG_Chatbot
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
``