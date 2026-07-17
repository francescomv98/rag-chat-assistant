import pytest
from langchain_core.documents import Document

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
    
class FakeEmbeddingService:
    """
    Fake embedding service for tests.
    """
    def __init__(self):
        self.last_query = None

    def similarity_search(self, query: str, k: int = 4):
        self.last_query = query

        return [
            Document(
                page_content="Paris is the capital of France."
            )
        ]   

class FakeOpenAIClient:
    """
    Fake OpenAI client for tests.
    """

    def __init__(self):
        self.last_prompt = None

    def generate(self, prompt: str):
        self.last_prompt = prompt
        return "Paris is the capital of France."

@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()

@pytest.fixture
def fake_vector_store():
    return FakeVectorStore()

@pytest.fixture
def fake_embedding_service():
    return FakeEmbeddingService()

@pytest.fixture
def fake_openai_client():
    return FakeOpenAIClient()