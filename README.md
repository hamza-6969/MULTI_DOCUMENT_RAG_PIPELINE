# Multi-Document RAG Pipeline

A Streamlit-based multi-document Retrieval-Augmented Generation (RAG) chatbot. The app lets users upload documents, build a local vector database, and ask questions using a LangGraph-powered RAG workflow with ChromaDB retrieval, OpenAI embeddings, Groq-hosted LLMs, Cohere reranking, and Tavily web search fallback.

## Overview

This project combines document upload, vector search, multi-query retrieval, reranking, answer generation, and web search routing into one local Streamlit application.

Users can upload multiple documents, build a knowledge base, and ask questions about the uploaded content. The pipeline can also route internet/current-event questions to Tavily search when needed.

## Features

- Upload multiple `PDF`, `TXT`, and `CSV` files.
- Build a ChromaDB vector database from uploaded documents.
- Ask questions over the uploaded knowledge base.
- Generate multiple query variations for broader retrieval.
- Combine retrieved results using reciprocal rank fusion.
- Rerank retrieved documents with Cohere reranking.
- Grade retrieved documents for relevance.
- Grade generated answers for grounding and usefulness.
- Use Tavily web search for internet or current-event questions.
- Run everything through a Streamlit frontend.

## Architecture

```text
Streamlit Upload
      -> LangChain Document Loaders
      -> Recursive Text Splitter
      -> OpenAI Embeddings
      -> ChromaDB Vector Store
      -> Retriever
      -> LangGraph RAG Workflow
      -> Answer
```

The main flow is:

1. `app.py` collects uploaded files from the user.
2. `main.py` saves and loads the files with LangChain loaders.
3. Documents are split into chunks.
4. Chunks are embedded with OpenAI embeddings.
5. Chunks are stored in ChromaDB.
6. A retriever is passed into the LangGraph workflow.
7. The graph routes questions to document retrieval, web search, or fallback generation.
8. The final answer is returned to the Streamlit UI.

## Project Structure

```text
app.py              # Streamlit frontend
main.py             # RAG pipeline, vectorstore, and LangGraph workflow
requirements.txt    # Python dependencies
README.md           # Project documentation
```

Runtime-generated folders may include:

```text
uploaded_files/     # Uploaded files saved locally for document loaders
chroma_db/          # ChromaDB persistent vector database
```

## Installation

### 1. Clone the Repository

```bash
git clone <your-repository-url>
cd MULTI_DOCUMENT_RAG_PIPELINE
```

### 2. Create a Virtual Environment

On Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
COHERE_API_KEY=your_cohere_api_key
TAVILY_API_KEY=your_tavily_api_key
OPENAI_API_KEY=your_openai_api_key
GROQ_API_KEY=your_groq_api_key
```

Required keys:

- `OPENAI_API_KEY`: used for OpenAI embeddings.
- `GROQ_API_KEY`: used for routing, query generation, grading, and answer generation.
- `COHERE_API_KEY`: used for Cohere reranking.
- `TAVILY_API_KEY`: used for Tavily web search.

## Usage

Start the Streamlit app:

```bash
streamlit run app.py
```

If you are using the included virtual environment on Windows, you can run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Then open the local URL shown in your terminal, usually:

```text
http://localhost:8501
```

In the app:

1. Upload one or more `PDF`, `TXT`, or `CSV` files.
2. Click `Build Knowledge Base`.
3. Ask a question about your uploaded documents.
4. For current-event or internet-based questions, the graph can route to Tavily web search.

## Dependencies

Core dependencies used by this project:

- `streamlit`
- `python-dotenv`
- `langchain`
- `langchain-core`
- `langchain-community`
- `langchain_cohere`
- `langchain-openai`
- `langchain-groq`
- `langgraph`
- `chromadb`
- `langchain-chroma`
- `pypdf`
- `bs4`
- `openai`

Install all dependencies with:

```bash
pip install -r requirements.txt
```

## Supported File Types

The current upload pipeline supports:

- `.pdf`
- `.txt`
- `.csv`

Each uploaded file is saved locally, loaded with the matching LangChain document loader, split into chunks, embedded, and added to the vector database.

## Troubleshooting

### `ImportError: cannot import name ... from main`

Make sure the imported function exists in `main.py` with the exact same name. For example:

```python
from main import build_vectorstore, build_app, ask_question
```

requires these functions to exist:

```python
def build_vectorstore(...):
    ...

def build_app(...):
    ...

def ask_question(...):
    ...
```

### `ValueError: Unsupported source type`

Check that the uploaded file extension is one of:

```text
pdf, txt, csv
```

The app detects file type from the uploaded file name.

### Tavily Search Does Not Work

Check that your `.env` file contains:

```env
TAVILY_API_KEY=your_tavily_api_key
```

Also make sure your environment has internet access.

### Groq Calls Fail

Check that your `.env` file contains:

```env
GROQ_API_KEY=your_groq_api_key
```

The pipeline uses Groq for routing, query generation, grading, and final answer generation.

### OpenAI Embeddings Fail

Check that your `.env` file contains:

```env
OPENAI_API_KEY=your_openai_api_key
```

The pipeline uses OpenAI embeddings to build the vector database.

### Cohere Reranking Fails

Check that your `.env` file contains:

```env
COHERE_API_KEY=your_cohere_api_key
```

The pipeline currently keeps Cohere for reranking retrieved documents.

### ChromaDB Reuses Old Documents

The current setup uses:

```text
./chroma_db
```

as the Chroma persistence directory. If you want a fresh database, clear that folder or change the collection/persistence strategy.

## Future Improvements

- Add support for `.docx` files.
- Add a reset button to clear the current vector database.
- Show retrieved source chunks in the UI.
- Add streaming responses.
- Add chat history.
- Add Docker support.
- Replace deprecated Tavily import with the newer `langchain-tavily` package.
- Add tests for upload, retrieval, routing, and web-search behavior.
