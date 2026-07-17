from pathlib import Path
from fastapi import UploadFile
from src.config.settings import settings
from src.services.pdf_service import PDFService
from src.services.embedding_service import EmbeddingService
from src.utils.logger import logger

class DocumentService:
    """
    Service responsible for document management.
    """

    def __init__(self, pdf_service: PDFService, embedding_service: EmbeddingService):
        self.pdf_service = pdf_service
        self.embedding_service = embedding_service

    def save_pdf(self, file: UploadFile) -> str:
        """
        Save uploaded PDF file locally.
        """
        upload_directory = Path(settings.upload_directory)

        file_path = upload_directory / file.filename

        with open(file_path, "wb") as buffer:
            buffer.write(file.file.read())

        return str(file_path)
    
    def ingest(self, file_path: str) -> None:
        """
        Load, split and store document embeddings.
        """
        logger.info(f"Starting ingestion: {file_path}")

        documents = self.pdf_service.load(file_path)

        chunks = self.pdf_service.split(documents)

        self.embedding_service.add_documents(chunks)

        logger.info("Document ingestion completed")