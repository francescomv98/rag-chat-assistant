from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.utils.logger import logger
from src.config.settings import settings

class PDFService:

    def load(self, file_path: str) -> list[Document]:
        """
        Load PDF Documents.
        """
        logger.info(f"Loading PDF: {file_path}")

        loader = PyPDFLoader(str(Path(file_path)))
        documents = loader.load()

        logger.info(f"Loaded {len(documents)} pages")

        return documents
    
    def split(self, documents: list[Document]) -> list[Document]:
        """
        Split LangChain Documents into smaller chunks.
        """
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)

        logger.info("Splitting document into chunks")

        chunks = text_splitter.split_documents(documents)

        logger.info(f"Created {len(chunks)} chunks")

        return chunks