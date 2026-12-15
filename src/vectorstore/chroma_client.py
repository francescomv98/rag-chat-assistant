from collections import Counter
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config.settings import settings
from src.utils.sources import source_filename


class ChromaClient:
    """
    Wrapper around Chroma vector database.
    """

    def __init__(self, embedding_function):
        self.vector_store = Chroma(
            collection_name=settings.collection_name,
            embedding_function=embedding_function,
            persist_directory=str(settings.chroma_directory)
        )

    def add_documents(self, documents: list[Document]) -> list[str]:
        """
        Add documents to the vector store and return their ids.
        """
        return self.vector_store.add_documents(documents)

    def similarity_search(self, query: str, k: int = 4) -> list[Document]:
        """
        Retrieve the most relevant documents.
        """
        return self.vector_store.similarity_search(query=query, k=k)

    def _all_metadata(self) -> tuple[list[str], list[dict]]:
        result = self.vector_store.get(include=["metadatas"])
        return result["ids"], result["metadatas"]

    def get_ids_by_filename(self, filename: str) -> list[str]:
        """
        Return the ids of every chunk that belongs to the given file.
        """
        ids, metadatas = self._all_metadata()
        return [
            chunk_id
            for chunk_id, metadata in zip(ids, metadatas)
            if source_filename(metadata) == filename
        ]

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self.vector_store.delete(ids=ids)

    def chunk_counts(self) -> dict[str, int]:
        """
        Return the number of stored chunks per file name.
        """
        _, metadatas = self._all_metadata()
        return dict(Counter(name for name in map(source_filename, metadatas) if name))

    def count(self) -> int:
        # Ids are always returned; include=[] skips loading the metadata.
        return len(self.vector_store.get(include=[])["ids"])

    def is_empty(self) -> bool:
        # Fetching a single id is enough, and no embedding is computed.
        return not self.vector_store.get(limit=1, include=[])["ids"]

    def reset(self) -> None:
        """
        Remove every chunk by dropping and recreating the collection.
        """
        self.vector_store.reset_collection()
