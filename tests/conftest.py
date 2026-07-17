import pytest

class FakeEmbeddings:
    """
    Fake embedding model for tests.
    """

    def embed_documents(self, texts):
        return [
            [0.1, 0.2, 0.3]
            for _ in texts
        ]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]

class FakeVectorStore:
    """
    Fake vector store for tests.
    """

    def __init__(self):
        self.documents = []

    def add_documents(self, documents):
        self.documents.extend(documents)

    def similarity_search(self, query, k=4):
        return self.documents[:k]

@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()

@pytest.fixture
def fake_vector_store():
    return FakeVectorStore()