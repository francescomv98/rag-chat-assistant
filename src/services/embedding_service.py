from langchain_core.documents import Document
from src.utils.logger import logger


class EmbeddingService:
    """
    Service responsible for storing and retrieving document embeddings.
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

    def replace_documents(self, filename: str, documents: list[Document]) -> None:
        """
        Store the chunks of a file, replacing any chunks previously stored for it.

        New chunks are added before the old ones are removed, so a failure while
        embedding leaves the previous version searchable.
        """
        old_ids = self.vector_store.get_ids_by_filename(filename)

        self.add_documents(documents)

        if old_ids:
            self.vector_store.delete_ids(old_ids)
            logger.info(f"Replaced {len(old_ids)} previous chunks of {filename}")

    def delete_documents(self, filename: str) -> int:
        """
        Delete every chunk of a file. Returns the number of chunks deleted.
        """
        ids = self.vector_store.get_ids_by_filename(filename)
        self.vector_store.delete_ids(ids)

        logger.info(f"Deleted {len(ids)} chunks of {filename}")

        return len(ids)

    def has_documents(self) -> bool:
        """
        Return True if at least one chunk is stored. Makes no call to the embedding model.
        """
        return not self.vector_store.is_empty()

    def chunk_counts(self) -> dict[str, int]:
        return self.vector_store.chunk_counts()

    def clear(self) -> int:
        """
        Delete every chunk from the vector store. Returns the number deleted.
        """
        total = self.vector_store.count()
        self.vector_store.reset()

        logger.info(f"Vector store cleared ({total} chunks deleted)")

        return total

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Retrieve similar documents from the vector store.
        """
        logger.info(f"Searching top {k} documents")

        documents = self.vector_store.similarity_search(query=query, k=k)

        logger.info(f"Retrieved {len(documents)} documents")

        return documents
