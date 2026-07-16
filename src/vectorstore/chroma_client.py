from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config.settings import settings

class ChromaClient:
    """
    Wrapper around Chroma vector database.
    """

    def __init__(self, embedding_function):
        self.vector_store = Chroma(
            collection_name="documents",
            embedding_function=embedding_function,
            persist_directory=settings.chroma_directory
        )

    def add_documents(self, documents: list[Document]) -> None:
        """
        Add documents to the vector store.
        """
        self.vector_store.add_documents(documents)
    
    def similarity_search(self, query: str, k: int = 4,) -> list[Document]:
        """
        Retrieve the most relevant documents.
        """
        return self.vector_store.similarity_search(query=query, k=k)