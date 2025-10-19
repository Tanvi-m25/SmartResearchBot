# SmartResearchBot

A RAG (Retrieval-Augmented Generation) chatbot using HuggingFace models for document-based Q&A.

## Features
- 🤖 Free AI using HuggingFace models
- 📚 Document retrieval with FAISS vector store
- 💬 Interactive command-line interface
- 🔒 Secure API key management

## Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/SmartResearchBot.git
cd SmartResearchBot
```

2. Create virtual environment:
```bash
python -m venv .venv
.venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create `.env` file (if using OpenAI):
```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini
```

5. Add your documents to `documents.txt`

6. Run the bot:
```bash
python query.py
```

## Usage
```
You: What is AI?
Bot: [AI-generated response based on your documents]
```

Type `exit` to quit.

## Technologies
- LangChain
- HuggingFace Transformers
- FAISS Vector Store
- Python 3.11+