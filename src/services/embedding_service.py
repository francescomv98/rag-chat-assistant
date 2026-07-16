from langchain_openai import OpenAIEmbeddings
from src.config.settings import settings
from src.vectorstore.chroma_client import ChromaClient
from langchain_core.documents import Document

class EmbeddingService:
    """
    Service responsible for generating embeddings.
    """

    def __init__(self):
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key
        )

        self.vector_store = ChromaClient(
            self.embeddings
        )
    
    def add_documents(self, documents: list[Document]) -> None:
        """
        Add documents to the vector store.
        """
        self.vector_store.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Retrieve similar documents from the vector store.
        """
        return self.vector_store.similarity_search(query=query, k=k)