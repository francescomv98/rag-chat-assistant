from langchain_core.documents import Document
from src.services.embedding_service import EmbeddingService

def test_add_and_search_documents(fake_embeddings, fake_vector_store):

    embedding_service = EmbeddingService(fake_embeddings, fake_vector_store)

    documents = [
        Document(
            page_content="Python is a programming language.",
            metadata={"source": "test"}
        ),
        Document(
            page_content="Paris is the capital of France.",
            metadata={"source": "test"}
        )
    ]

    embedding_service.add_documents(documents)

    results = embedding_service.similarity_search("What is Python?", k=1)

    assert len(results) == 1
    assert results[0].page_content == "Python is a programming language."


def test_has_documents(fake_embeddings, fake_vector_store):
    embedding_service = EmbeddingService(fake_embeddings, fake_vector_store)
    assert not embedding_service.has_documents()

    embedding_service.add_documents([Document(page_content="text", metadata={"source": "a.pdf"})])
    assert embedding_service.has_documents()