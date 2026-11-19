"""
Application services, created lazily on first use.

Creating them on demand (instead of at import time) means importing the app
does not open the vector database or build OpenAI clients, and lets tests
replace them through `app.dependency_overrides`.
"""
from functools import lru_cache

from langchain_openai import OpenAIEmbeddings

from src.config.settings import settings
from src.llm.openai_client import OpenAIClient
from src.services.document_service import DocumentService
from src.services.embedding_service import EmbeddingService
from src.services.pdf_service import PDFService
from src.services.rag_service import RAGService
from src.vectorstore.chroma_client import ChromaClient


@lru_cache
def get_embedding_service() -> EmbeddingService:
    embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
    return EmbeddingService(embeddings, ChromaClient(embeddings))


@lru_cache
def get_document_service() -> DocumentService:
    return DocumentService(PDFService(), get_embedding_service())


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService(get_embedding_service(), OpenAIClient())
