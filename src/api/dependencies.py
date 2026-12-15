from functools import lru_cache
from langchain_openai import OpenAIEmbeddings
from src.config.settings import settings
from src.llm.openai_client import OPENAI_MAX_RETRIES, OPENAI_TIMEOUT, OpenAIClient
from src.services.document_service import DocumentService
from src.services.embedding_service import EmbeddingService
from src.services.pdf_service import PDFService
from src.services.rag_service import RAGService
from src.vectorstore.chroma_client import ChromaClient


@lru_cache
def get_embedding_service() -> EmbeddingService:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        timeout=OPENAI_TIMEOUT,
        max_retries=OPENAI_MAX_RETRIES
    )
    return EmbeddingService(embeddings, ChromaClient(embeddings))


@lru_cache
def get_document_service() -> DocumentService:
    return DocumentService(PDFService(), get_embedding_service())


@lru_cache
def get_rag_service() -> RAGService:
    return RAGService(get_embedding_service(), OpenAIClient())
