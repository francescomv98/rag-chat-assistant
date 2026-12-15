import threading
from functools import lru_cache, wraps
from langchain_openai import OpenAIEmbeddings
from src.config.settings import settings
from src.llm.openai_client import OPENAI_MAX_RETRIES, OPENAI_TIMEOUT, OpenAIClient
from src.services.document_service import DocumentService
from src.services.embedding_service import EmbeddingService
from src.services.pdf_service import PDFService
from src.services.rag_service import RAGService
from src.vectorstore.chroma_client import ChromaClient

# FastAPI runs these functions in a thread pool, and lru_cache alone may call a
# function twice when two threads ask for it at the same time. That could create
# two ChromaClient instances: after "delete all" through one of them, the other
# would keep pointing at the deleted collection and every chat would fail.
# Reentrant, because the services ask for the embedding service while being created.
_creation_lock = threading.RLock()


def singleton(factory):
    """
    Create the object once, on first use, even when the first requests arrive together.
    """
    cached = lru_cache(maxsize=None)(factory)

    @wraps(factory)
    def get():
        with _creation_lock:
            return cached()

    get.cache_clear = cached.cache_clear
    return get


@singleton
def get_embedding_service() -> EmbeddingService:
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        timeout=OPENAI_TIMEOUT,
        max_retries=OPENAI_MAX_RETRIES
    )
    return EmbeddingService(embeddings, ChromaClient(embeddings))


@singleton
def get_document_service() -> DocumentService:
    return DocumentService(PDFService(), get_embedding_service())


@singleton
def get_rag_service() -> RAGService:
    return RAGService(get_embedding_service(), OpenAIClient())
