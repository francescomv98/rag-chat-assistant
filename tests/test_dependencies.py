import threading
import time
import pytest
from src.api import dependencies
from src.api.dependencies import singleton
from src.config.settings import settings


def test_singleton_creates_the_object_once_under_concurrent_calls():
    calls = []

    @singleton
    def get_service():
        calls.append(1)
        time.sleep(0.05)  # Leaves time for the other threads to ask for it meanwhile.
        return object()

    results = []
    threads = [threading.Thread(target=lambda: results.append(get_service())) for _ in range(10)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(calls) == 1
    assert all(result is results[0] for result in results)


@pytest.fixture
def fresh_dependencies(tmp_path, monkeypatch):
    """
    Build the real services on a temporary Chroma folder (no OpenAI call is made).
    """
    monkeypatch.setattr(settings, "chroma_directory", tmp_path / "chroma")
    getters = (dependencies.get_embedding_service, dependencies.get_document_service, dependencies.get_rag_service)
    for getter in getters:
        getter.cache_clear()
    yield
    for getter in getters:
        getter.cache_clear()


def test_chat_and_documents_share_the_same_vector_store(fresh_dependencies):
    document_service = dependencies.get_document_service()
    rag_service = dependencies.get_rag_service()

    assert document_service.embedding_service is rag_service.embedding_service
    assert document_service is dependencies.get_document_service()
