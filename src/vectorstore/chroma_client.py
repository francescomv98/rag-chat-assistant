from collections import Counter
import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from src.config.settings import settings
from src.utils.logger import logger
from src.utils.sources import source_filename


class ChromaClient:
    """
    Wrapper around Chroma vector database.
    """

    def __init__(self, embedding_function):
        self.client = chromadb.PersistentClient(path=str(settings.chroma_directory))
        self.vector_store = Chroma(
            client=self.client,
            collection_name=settings.collection_name,
            embedding_function=embedding_function
        )

    def _batch_size(self) -> int:
        """
        Largest number of chunks Chroma accepts in one write.
        """
        return self.client.get_max_batch_size()

    def _batches(self, items: list) -> list[list]:
        size = self._batch_size()
        return [items[start:start + size] for start in range(0, len(items), size)]

    def add_documents(self, documents: list[Document]) -> list[str]:
        """
        Add documents to the vector store and return their ids.

        Chroma rejects writes larger than its maximum batch size (a few thousand
        chunks, that is a PDF of roughly 1,500 pages), so the documents are added
        in batches. If a batch fails, the chunks already added are removed, so a
        failed upload leaves nothing behind.
        """
        ids: list[str] = []
        try:
            for batch in self._batches(documents):
                ids.extend(self.vector_store.add_documents(batch))
        except BaseException:
            # If the cleanup fails too, the original error is the one worth reporting.
            try:
                self.delete_ids(ids)
            except Exception:
                logger.exception(f"Unable to remove {len(ids)} chunks of a failed upload")
            raise

        return ids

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
        # Deletions have the same batch size limit as additions.
        for batch in self._batches(ids):
            self.vector_store.delete(ids=batch)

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
