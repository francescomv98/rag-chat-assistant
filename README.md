# RAG Chat Assistant

A Retrieval-Augmented Generation (RAG) API built with FastAPI, LangChain, ChromaDB and OpenAI.

The application allows users to upload PDF documents, process their content, generate embeddings, store them in a vector database and ask questions using a RAG pipeline grounded on the uploaded documents.

The goal of this project is to demonstrate the implementation of a production-oriented RAG system with a clean architecture and separated responsibilities.

## Features

- PDF document upload
- PDF text extraction
- Document chunking
- OpenAI embeddings generation
- ChromaDB vector storage
- Similarity search retrieval
- Retrieval-Augmented Generation pipeline
- FastAPI REST API
- Pydantic-based configuration management
- Structured logging
- Error handling for API endpoints
- Unit tests with pytest

## Architecture

The application follows a layered architecture designed to separate responsibilities between API handling, business logic, document processing and external services.

```
                    Client
                       |
                       v
              +----------------+
              |    FastAPI     |
              |  API Layer     |
              +----------------+
                 |          |
                 |          |
                 v          v
        +--------------+  +--------------+
        | Upload API   |  |  Chat API    |
        +--------------+  +--------------+
                 |          |
                 v          v
        +--------------------------+
        |     DocumentService      |
        |--------------------------|
        | - Save PDF               |
        | - Load documents         |
        | - Split documents        |
        | - Create embeddings      |
        +--------------------------+
                    |
                    v
        +--------------------------+
        |    EmbeddingService      |
        |--------------------------|
        | - Generate embeddings    |
        | - Similarity search      |
        +--------------------------+
                    |
                    v
        +--------------------------+
        |      ChromaDB            |
        |    Vector Database       |
        +--------------------------+
                    ^
                    |
        +--------------------------+
        |       RAGService         |
        |--------------------------|
        | - Retrieve chunks        |
        | - Build context          |
        | - Create prompt          |
        | - Generate answer        |
        +--------------------------+
                    |
                    v
        +--------------------------+
        |       OpenAI LLM         |
        +--------------------------+
```
## How it works

The RAG pipeline follows these steps:

1. A user uploads a PDF document through the `/upload` endpoint.
2. The document is loaded and split into smaller chunks.
3. Text chunks are converted into vector embeddings using OpenAI Embeddings.
4. Embeddings are stored in ChromaDB.
5. A user sends a question through the `/chat` endpoint.
6. The system retrieves the most relevant chunks from the vector database.
7. Retrieved context is injected into the prompt and sent to the LLM.
8. The final answer is generated based only on the retrieved document context.

## Main Components

### API Layer
Handles HTTP requests and responses using FastAPI.

### Document Service
Responsible for document ingestion:
- saving uploaded PDFs;
- loading PDF content;
- splitting documents into chunks;
- storing embeddings.

### Embedding Service
Responsible for:
- generating embeddings;
- interacting with the vector store;
- retrieving relevant document chunks.

### RAG Service
Implements the Retrieval-Augmented Generation pipeline:
1. retrieve relevant chunks;
2. build the context;
3. create the prompt;
4. generate the final answer using the LLM.

### Vector Store
ChromaDB is used to persist embeddings and perform similarity search.

## Tech Stack

### Backend
- Python
- FastAPI
- Pydantic Settings

### AI / LLM
- LangChain
- OpenAI API
- OpenAI Embeddings

### Vector Database
- ChromaDB

### Document Processing
- PyPDFLoader
- LangChain Text Splitters

### Testing
- Pytest

### Development Tools
- Git
- Virtual Environment

## Project Structure

```
rag-chat-assistant/
│
├── src/
│   │
│   ├── api/
│   │   └── routes.py              # FastAPI endpoints
│   │
│   ├── config/
│   │   └── settings.py            # Application configuration
│   │
│   ├── llm/
│   │   └── openai_client.py       # OpenAI client wrapper
│   │
│   ├── schemas/
│   │   ├── chat.py                # Chat request/response models
│   │   └── upload.py              # Upload response model
│   │
│   ├── services/
│   │   ├── document_service.py    # Document ingestion pipeline
│   │   ├── embedding_service.py   # Embeddings and retrieval
│   │   ├── pdf_service.py         # PDF loading and splitting
│   │   └── rag_service.py         # RAG workflow
│   │
│   ├── vectorstore/
│   │   └── chroma_client.py       # ChromaDB wrapper
│   │
│   ├── utils/
│   │   └── logger.py              # Logging configuration
│   │
│   └── main.py                    # FastAPI application entrypoint
│
├── tests/
│   ├── conftest.py                # Shared test fixtures
│   ├── test_pdf_service.py
│   ├── test_document_service.py
│   └── test_embedding_service.py
│
├── data/
│   └── uploads/                   # Uploaded PDF documents
│
├── .env                           # Environment variables
├── requirements.txt
└── README.md
```
## Installation

### Requirements

- Python 3.11+
- OpenAI API key

### Clone the repository

```bash
git clone https://github.com/francescomv98/rag-chat-assistant.git

cd rag-chat-assistant
```

### Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

Windows:

```bash
.venv\Scripts\activate
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
APP_NAME=RAG Chat Assistant
APP_VERSION=1.0.0

UPLOAD_DIRECTORY=data/uploads

OPENAI_API_KEY=your_openai_api_key

EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4.1-mini

CHROMA_DIRECTORY=chroma_db

CHUNK_SIZE=1000
CHUNK_OVERLAP=200
TOP_K=5
```

The application uses Pydantic Settings to load configuration values from the environment.

## Running the Application

Start the FastAPI server:

```bash
uvicorn src.main:app --reload
```

The API will be available at:

```
http://localhost:8000
```

Interactive API documentation:

```
http://localhost:8000/docs
```

## API Usage

### Upload a PDF document

Endpoint:

```
POST /upload
```

Upload a PDF file. The document will be:

1. saved locally;
2. loaded and split into chunks;
3. converted into embeddings;
4. stored in ChromaDB.

Example response:

```json
{
  "filename": "document.pdf",
  "path": "data/uploads/document.pdf",
  "status": "indexed"
}
```

### Ask questions

Endpoint:

```
POST /chat
```

Example request:

```json
{
  "question": "What does this document contain?"
}
```

Example response:

```json
{
  "answer": "The document contains..."
}
```
