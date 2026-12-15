"""
Integration tests against a real (temporary) Chroma database with fake embeddings.
"""
import pytest
from langchain_core.documents import Document
from src.config.settings import settings
from src.vectorstore.chroma_client import ChromaClient


@pytest.fixture
def chroma(tmp_path, monkeypatch, fake_embeddings):
    monkeypatch.setattr(settings, "chroma_directory", tmp_path / "chroma")
    return ChromaClient(fake_embeddings)


def docs(source, n):
    return [Document(page_content=f"{source} {i}", metadata={"source": source, "page": i}) for i in range(n)]


def test_add_count_and_delete_by_filename(chroma):
    assert chroma.is_empty()

    chroma.add_documents(docs("a.pdf", 3) + docs("data\\uploads\\b.pdf", 2))

    assert chroma.count() == 5
    assert not chroma.is_empty()
    assert chroma.chunk_counts() == {"a.pdf": 3, "b.pdf": 2}

    ids = chroma.get_ids_by_filename("b.pdf")
    assert len(ids) == 2

    chroma.delete_ids(ids)
    assert chroma.chunk_counts() == {"a.pdf": 3}


def test_reset_empties_collection_and_stays_usable(chroma):
    chroma.add_documents(docs("a.pdf", 3))

    chroma.reset()
    assert chroma.count() == 0
    assert chroma.is_empty()
    assert chroma.similarity_search("anything") == []

    chroma.add_documents(docs("c.pdf", 1))
    assert chroma.chunk_counts() == {"c.pdf": 1}


def test_add_and_delete_in_batches(chroma, monkeypatch):
    monkeypatch.setattr(chroma, "_batch_size", lambda: 2)

    ids = chroma.add_documents(docs("a.pdf", 5))

    assert len(ids) == 5
    assert chroma.chunk_counts() == {"a.pdf": 5}

    chroma.delete_ids(ids)
    assert chroma.is_empty()


def test_failed_batch_removes_the_chunks_already_added(chroma, monkeypatch):
    monkeypatch.setattr(chroma, "_batch_size", lambda: 2)
    add = chroma.vector_store.add_documents
    calls = []

    def fail_on_second_batch(batch):
        calls.append(batch)
        if len(calls) == 2:
            raise RuntimeError("Chroma error")
        return add(batch)

    monkeypatch.setattr(chroma.vector_store, "add_documents", fail_on_second_batch)

    with pytest.raises(RuntimeError):
        chroma.add_documents(docs("a.pdf", 5))

    assert chroma.is_empty()


def test_failed_cleanup_keeps_the_original_error(chroma, monkeypatch):
    monkeypatch.setattr(chroma, "_batch_size", lambda: 2)
    add = chroma.vector_store.add_documents
    calls = []

    def fail_on_second_batch(batch):
        calls.append(batch)
        if len(calls) == 2:
            raise RuntimeError("original error")
        return add(batch)

    def fail_cleanup(ids):
        raise ConnectionError("cleanup error")

    monkeypatch.setattr(chroma.vector_store, "add_documents", fail_on_second_batch)
    monkeypatch.setattr(chroma, "delete_ids", fail_cleanup)

    with pytest.raises(RuntimeError, match="original error"):
        chroma.add_documents(docs("a.pdf", 5))
