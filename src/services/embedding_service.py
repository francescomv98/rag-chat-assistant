from langchain_core.documents import Document
from src.utils.logger import logger

class EmbeddingService:
    """
    Service responsible for generating embeddings.
    """

    def __init__(self, embeddings, vector_store):
        self.embeddings = embeddings
        self.vector_store = vector_store
    
    def add_documents(self, documents: list[Document]) -> None:
        """
        Add documents to the vector store.
        """
        logger.info(f"Adding {len(documents)} documents to vector store")

        self.vector_store.add_documents(documents)

        logger.info("Documents stored successfully")

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Retrieve similar documents from the vector store.
        """
        logger.info(f"Searching top {k} documents")

        documents = self.vector_store.similarity_search(query=query, k=k)

        logger.info(f"Retrieved {len(documents)} documents")

        return documents