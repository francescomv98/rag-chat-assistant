# RAG Chat Assistant

Chat with your PDF documents. Upload a PDF, ask a question, and get an answer based **only** on the content of your documents, with the file and page it came from.

Built with **FastAPI**, **LangChain**, **ChromaDB** and **OpenAI**, using a layered architecture that keeps the API, the business logic and the external services separate.

![RAG Chat Assistant web interface](docs/screenshot.png)

---

## Table of Contents

- [Features](#features)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [Using the Web Interface](#using-the-web-interface)
- [API Reference](#api-reference)
- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Limitations](#limitations)

---

## Features

**Chat with documents**
- Answers only questions about the uploaded PDFs, using only their content
- Questions on other topics, or whose answer isn't in the documents, get a default reply instead of an answer
- Every reply, default replies included, comes in the same language as the question
- Each answer lists the source files and pages (default replies have no sources)

**Document management**
- Upload by drag & drop from the web interface or through the REST API
- List indexed documents with their size and number of chunks
- Delete a single document or all of them, from both the uploads folder and the vector database
- Re-uploading a file replaces its previous version instead of duplicating it

**Robustness**
- Upload checks: `.pdf` name, safe file name (no path traversal, no invalid characters), real PDF content, size limit
- Corrupted and password-protected PDFs are rejected with a clear message (PDFs that only restrict printing or copying are read normally)
- A failed upload leaves nothing behind, and a failed re-upload keeps the previous version
- Concurrent uploads and deletions are serialized, so they can't leave duplicate chunks
- Large PDFs (thousands of chunks) are stored in batches, within ChromaDB's limits
- Clear error codes: `400` invalid file, `404` not found, `409` name conflict, `413` file too large
- Each request to OpenAI times out after 60 seconds and is retried up to 2 times, instead of hanging
- Configuration validated at startup with Pydantic Settings (an empty API key stops the app with a clear error)

**Developer experience**
- Interactive API docs (Swagger UI)
- Structured logging
- Test suite that runs offline: no OpenAI calls, no real database

---

## Quick Start

### Requirements

- Python 3.11+
- An [OpenAI API key](https://platform.openai.com/api-keys)

### 1. Clone the repository

```bash
git clone https://github.com/francescomv98/rag-chat-assistant.git
cd rag-chat-assistant
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

| OS | Command |
|---|---|
| Windows (PowerShell / Command Prompt) | `.venv\Scripts\activate` |
| Windows (Git Bash) | `source .venv/Scripts/activate` |
| Linux / macOS | `source .venv/bin/activate` |

Run all the following commands from the project root, with the virtual environment active.

> **Windows PowerShell:** if activation fails with *"running scripts is disabled on this system"*, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your OpenAI API key

Copy the example configuration file to `.env`:

| OS | Command |
|---|---|
| Windows | `copy .env.example .env` |
| Linux / macOS | `cp .env.example .env` |

Then open `.env` and set your key:

```env
OPENAI_API_KEY=sk-...
```

This is the only required setting: the application won't start while it is missing or empty. The other settings are listed, commented out, with their default values; see [Configuration](#configuration).

> `.env` is ignored by git, so your key is never committed. `.env.example` is the template that is committed.

### 5. Start the server

```bash
uvicorn src.main:app --reload
```

| URL | What you get |
|---|---|
| http://localhost:8000/ui | Web interface |
| http://localhost:8000/docs | Interactive API documentation |
| http://localhost:8000/health | Health check |

---

## Configuration

Settings are read from environment variables or from the `.env` file (start from [`.env.example`](.env.example)). Environment variables take precedence over the `.env` file.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — (required) | OpenAI API key |
| `CHAT_MODEL` | `gpt-4.1-mini` | Model used to generate answers (it must support [structured outputs](https://platform.openai.com/docs/guides/structured-outputs)) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Model used to create embeddings |
| `UPLOAD_DIRECTORY` | `data/uploads` | Folder where uploaded PDFs are stored |
| `CHROMA_DIRECTORY` | `chroma_db` | Folder where ChromaDB stores its data |
| `COLLECTION_NAME` | `documents` | ChromaDB collection name |
| `CHUNK_SIZE` | `1000` | Maximum characters per chunk |
| `CHUNK_OVERLAP` | `200` | Characters shared by consecutive chunks (must be smaller than `CHUNK_SIZE`) |
| `TOP_K` | `5` | Number of chunks retrieved for each question |
| `MAX_UPLOAD_SIZE_MB` | `20` | Maximum size of an uploaded PDF |
| `APP_NAME` | `RAG Chat Assistant` | Name shown in the API docs |
| `APP_VERSION` | `1.0.0` | Version shown in the API docs |

Relative paths are resolved from the project root, so the application uses the same folders whichever directory you start it from. `UPLOAD_DIRECTORY` and `CHROMA_DIRECTORY` can't be empty: an empty value would point to the project root, so the application refuses to start.

> **Note:** if you change `EMBEDDING_MODEL`, clear the existing documents and upload them again. Embeddings created by different models can't be compared.

---

## Using the Web Interface

Open **http://localhost:8000/ui**.

1. **Upload:** drag one or more PDFs onto the upload area, or click it to choose files. Each file is indexed as soon as it is uploaded.
2. **Ask:** type a question and press <kbd>Enter</kbd> (<kbd>Shift</kbd>+<kbd>Enter</kbd> adds a new line).
3. **Check the sources:** under each answer you'll see the files and pages it was based on.
4. **Clean up:** use the trash icon to delete a document, or **Clear all** to delete everything.

The document list also shows problems: **not indexed** means a file has no chunks in the database, and **file missing** means chunks exist but the PDF is gone. Deleting the entry cleans up both.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `POST` | `/upload` | Upload and index a PDF |
| `GET` | `/documents` | List documents |
| `DELETE` | `/documents/{filename}` | Delete one document |
| `DELETE` | `/documents` | Delete all documents |
| `POST` | `/chat` | Ask a question |

### `POST /upload`

Uploads a PDF as `multipart/form-data` (field name: `file`).

```bash
curl -F "file=@document.pdf" http://localhost:8000/upload
```

```json
{
  "filename": "document.pdf",
  "chunks": 12,
  "status": "indexed"
}
```

| Status | Meaning |
|---|---|
| `200` | Document indexed |
| `400` | Not a valid PDF, password-protected, invalid file name, or no extractable text |
| `409` | A document with the same name in different letter case already exists |
| `413` | File larger than `MAX_UPLOAD_SIZE_MB` |
| `500` | Indexing failed (for example, an OpenAI error) |

If a file with the same name already exists, it is replaced, together with its chunks. A name that differs only in letter case (`Report.pdf` and `report.pdf`) is rejected with `409`, because Windows and macOS treat both as the same file: upload it with the existing name to replace it, or delete the existing document first.

The size limit is checked once the whole file has been received, so it doesn't protect the server against very large uploads.

The file name must end in `.pdf`, be at most 255 characters long, and not contain control characters or any of `< > : " | ? *`. Any folder part of the name is ignored.

### `GET /documents`

```bash
curl http://localhost:8000/documents
```

```json
[
  { "filename": "document.pdf", "size_bytes": 29498, "chunks": 12 }
]
```

`size_bytes` is `null` when the file is missing from the uploads folder; `chunks` is `0` when the file is not indexed.

### `DELETE /documents/{filename}`

Deletes the file from the uploads folder and all its chunks from ChromaDB.

```bash
curl -X DELETE http://localhost:8000/documents/document.pdf
```

```json
{ "files_deleted": 1, "chunks_deleted": 12, "status": "deleted" }
```

Returns `404` if the document exists neither as a file nor in the database.

### `DELETE /documents`

Deletes **all** documents: every PDF in the uploads folder and the whole ChromaDB collection. Hidden files (such as `.gitkeep`) and files that are not PDFs are kept.

```bash
curl -X DELETE http://localhost:8000/documents
```

```json
{ "files_deleted": 3, "chunks_deleted": 41, "status": "deleted" }
```

### `POST /chat`

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What does this document contain?"}'
```

```json
{
  "answer": "The document contains...",
  "sources": [
    { "filename": "document.pdf", "page": 1 }
  ]
}
```

Page numbers start from 1. Empty questions are rejected with `422`.

The assistant only answers questions about the uploaded documents, in the language of the question. In the other cases it returns a default reply, translated into the language of the question, with an empty `sources` list:

| Case | Default reply (in English) |
|---|---|
| No document uploaded yet | *I can only answer questions about the uploaded documents, and no document has been uploaded yet. Upload a PDF, then ask your question again.* |
| Question on another topic, or answer not in the documents | *I can only answer questions about the uploaded documents, and I couldn't find the answer in them. I can't answer questions on other topics.* |

For example, asking *"Chi ha vinto i mondiali del 2006?"* about a document on another subject returns:

```json
{
  "answer": "Posso rispondere solo a domande sui documenti caricati e non ho trovato la risposta al loro interno. Non posso rispondere a domande su altri argomenti.",
  "sources": []
}
```

Default replies always replace whatever the model wrote, so a question on another topic never gets an answer from the model's general knowledge. The second reply is also used when OpenAI refuses a question for safety reasons, instead of returning an error.

Default replies are translated by the chat model, in a separate short call (when no document is uploaded, it is the only call: no embeddings, no search). If a translation fails, the English reply is returned.

---

## How It Works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[Validate]
        B --> C[Extract text<br/>per page]
        C --> D[Split into<br/>chunks]
        D --> E[Create<br/>embeddings]
        E --> F[(ChromaDB)]
    end

    subgraph Question answering
        Q[Question] --> R[Embed<br/>question]
        R --> S[Retrieve top-k<br/>chunks]
        F --> S
        S --> T[Build prompt<br/>with context]
        T --> U[OpenAI LLM]
        U --> V[Answer + sources]
    end
```

**Ingestion**
1. The uploaded file is written to a temporary file and checked (name, PDF content, size).
2. `pypdf` extracts the text of each page; pages without text are skipped.
3. The text is split into overlapping chunks (`CHUNK_SIZE` / `CHUNK_OVERLAP`). Each chunk keeps its file name and page number.
4. OpenAI creates an embedding for each chunk, and the chunks are stored in ChromaDB. Chunks from a previous upload with the same name are removed only after the new ones are stored.
5. Only then is the PDF moved into the uploads folder.

**Question answering**
1. If no chunk is stored yet, the model only translates the "no documents" default reply into the language of the question.
2. The question is turned into an embedding.
3. ChromaDB returns the `TOP_K` most similar chunks.
4. The model gets its rules in a system message (answer only from the excerpts, in the language of the question, otherwise don't answer), and the excerpts with the question in a separate user message. Keeping them apart makes it harder for a question or a document to override the rules.
5. The model returns a structured reply: the answer, and whether it was answered from the excerpts.
6. An answer is returned with the distinct files and pages of the chunks used. Otherwise the second default reply is translated into the language of the question and returned without sources.

---

## Architecture

Each layer has a single responsibility and receives its dependencies through the constructor. This keeps every part easy to test on its own.

```mermaid
flowchart TB
    UI[Web interface<br/>src/static] --> API
    Client[REST client] --> API
    API[FastAPI routes<br/>src/api] --> DS[DocumentService]
    API --> RS[RAGService]
    DS --> PS[PDFService]
    DS --> ES[EmbeddingService]
    RS --> ES
    RS --> LLM[OpenAIClient]
    ES --> VS[ChromaClient]
    VS --> DB[(ChromaDB)]
    ES -.-> EMB[OpenAI Embeddings]
    LLM -.-> OAI[OpenAI Chat]
```

| Component | Responsibility |
|---|---|
| **API routes** | HTTP handling, validation, mapping errors to status codes |
| **Dependencies** | Create each service once, when first needed (also when the first requests arrive together); tests can replace them |
| **DocumentService** | Upload, ingestion, listing and deletion of documents |
| **PDFService** | Text extraction and chunking |
| **EmbeddingService** | Store, replace, delete and search chunks |
| **RAGService** | Retrieval, prompt construction, answer and sources |
| **OpenAIClient** | Wrapper around the chat model |
| **ChromaClient** | Wrapper around the ChromaDB collection |

---

## Project Structure

```
rag-chat-assistant/
├── src/
│   ├── api/
│   │   ├── dependencies.py        # Lazily created services (replaceable in tests)
│   │   └── routes.py              # FastAPI endpoints
│   ├── config/
│   │   └── settings.py            # Configuration and validation
│   ├── llm/
│   │   └── openai_client.py       # OpenAI chat model wrapper
│   ├── schemas/
│   │   ├── chat.py                # Chat request/response models
│   │   ├── document.py            # Document list/delete models
│   │   └── upload.py              # Upload response model
│   ├── services/
│   │   ├── document_service.py    # Upload, ingestion, listing, deletion
│   │   ├── embedding_service.py   # Storing and searching chunks
│   │   ├── errors.py              # Document error types
│   │   ├── pdf_service.py         # PDF text extraction and chunking
│   │   └── rag_service.py         # RAG pipeline
│   ├── static/                    # Web interface (served at /ui)
│   │   ├── index.html
│   │   ├── styles.css
│   │   └── app.js
│   ├── utils/
│   │   ├── logger.py              # Logging configuration
│   │   └── sources.py             # Helpers for chunk sources
│   ├── vectorstore/
│   │   └── chroma_client.py       # ChromaDB wrapper
│   └── main.py                    # Application entry point
├── tests/
│   ├── conftest.py                # Fixtures, fakes and PDF generator
│   ├── test_chroma_client.py      # Integration tests on a temporary ChromaDB
│   ├── test_dependencies.py       # Services are created once, even under concurrent requests
│   ├── test_document_service.py
│   ├── test_embedding_service.py
│   ├── test_pdf_service.py
│   ├── test_rag_service.py
│   ├── test_routes.py
│   └── test_settings.py
├── data/
│   └── uploads/                   # Uploaded PDFs (gitignored)
├── chroma_db/                     # Vector database (gitignored)
├── .env.example                   # Configuration template (copy it to .env)
├── .env                           # Local configuration (gitignored)
├── requirements.txt
└── README.md
```

---

## Testing

```bash
pytest
```

The test suite runs completely offline and never touches your real data:

- **OpenAI** is replaced by fake embedding and chat clients.
- **ChromaDB** is replaced by an in-memory fake, except in `test_chroma_client.py`, which uses a real ChromaDB in a temporary folder.
- **Uploads** go to a temporary folder.
- **Test PDFs** are generated on the fly, so the tests need no sample files.
- **No `.env` needed:** a dummy `OPENAI_API_KEY` is used when none is set in the environment. Your real key is never sent anywhere, because OpenAI is replaced by fakes.

---

## Limitations

This is a learning and demo project. Known limitations:

- **No authentication.** Anyone who can reach the server can upload, read and delete documents. Don't expose it publicly as is.
- **No OCR.** Scanned PDFs (images only) are rejected because there is no text to extract.
- **No conversation memory.** Each question is answered on its own, without the previous messages.
- **Single shared collection.** All users and documents share the same knowledge base.
- **Unique file names.** Documents are identified by file name, so uploading a different file with the same name replaces the previous one. Names that differ only in letter case are rejected.
- **Clearing while chatting.** A question or a document list request that arrives at the exact moment of a "Clear all" can fail once; the next one works.
- **The topic restriction relies on the model.** The model decides whether a question is about the documents and recognizes its language. It follows the rules reliably, but this is not a hard guarantee, especially against deliberate attempts to get around them.
