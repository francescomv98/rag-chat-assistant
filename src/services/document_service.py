import os
import re
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import BinaryIO
from src.config.settings import settings
from src.services.embedding_service import EmbeddingService
from src.services.errors import (DocumentConflictError, DocumentNotFoundError, DocumentTooLargeError,
                                 InvalidDocumentError)
from src.services.pdf_service import PDFService
from src.utils.logger import logger

PDF_SIGNATURE = b"%PDF-"
COPY_BUFFER_SIZE = 1024 * 1024
TEMP_SUFFIX = ".part"
MAX_FILENAME_LENGTH = 255
# Characters that are invalid in Windows file names, plus control characters.
# Rejected on every platform so the same names work everywhere.
INVALID_FILENAME_CHARS = re.compile(r'[<>:"|?*\x00-\x1f]')


@dataclass
class IngestResult:
    filename: str
    chunks: int


@dataclass
class DocumentInfo:
    filename: str
    size_bytes: int | None
    chunks: int


@dataclass
class DeleteResult:
    files_deleted: int
    chunks_deleted: int


def sanitize_filename(filename: str | None) -> str:
    """
    Reduce a client-supplied name to a bare PDF file name.

    Directory components are stripped (both "/" and "\\"), which prevents
    path traversal such as "../../src/main.py".
    """
    name = PureWindowsPath(filename or "").name.strip()

    if not name or name.startswith(".") or not name.lower().endswith(".pdf"):
        raise InvalidDocumentError("A file name ending in .pdf is required.")

    if len(name) > MAX_FILENAME_LENGTH:
        raise InvalidDocumentError(f"The file name must be at most {MAX_FILENAME_LENGTH} characters long.")

    if INVALID_FILENAME_CHARS.search(name):
        raise InvalidDocumentError('The file name must not contain control characters or any of < > : " | ? *')

    return name


class DocumentService:
    """
    Service responsible for document management.
    """

    def __init__(self, pdf_service: PDFService, embedding_service: EmbeddingService, upload_directory: Path | None = None, max_upload_size_bytes: int | None = None):
        self.pdf_service = pdf_service
        self.embedding_service = embedding_service
        self.upload_directory = Path(upload_directory or settings.upload_directory)
        self.max_upload_size_bytes = max_upload_size_bytes or settings.max_upload_size_bytes
        # Serializes changes to the uploads folder and the vector store. Requests
        # run in a thread pool, and without it two uploads of the same file could
        # both keep their chunks, or "delete all" could run in the middle of an upload.
        self._write_lock = threading.Lock()

    def _path_for(self, filename: str) -> Path:
        return self.upload_directory / sanitize_filename(filename)

    def _uploaded_pdfs(self) -> list[Path]:
        """
        Return the visible PDF files in the uploads folder (temporary uploads are hidden).
        """
        if not self.upload_directory.is_dir():
            return []
        return [
            path
            for path in self.upload_directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf" and not path.name.startswith(".")
        ]

    def _check_case_conflict(self, name: str) -> None:
        """
        Reject a name that differs from an existing document only in letter case.

        On Windows and macOS "Report.pdf" and "report.pdf" are the same file, but
        the vector store keeps them apart: allowing both would leave duplicate
        chunks, and deleting one entry would delete the other one's file.
        """
        existing = {path.name for path in self._uploaded_pdfs()} | set(self.embedding_service.chunk_counts())
        for other in existing:
            if other != name and other.casefold() == name.casefold():
                raise DocumentConflictError(
                    f'A document named "{other}" already exists. '
                    "Upload the file with exactly that name to replace it, or delete it first."
                )

    def _write_temp_file(self, stream: BinaryIO) -> Path:
        """
        Copy the upload into a temporary file, enforcing size and PDF signature.
        """
        self.upload_directory.mkdir(parents=True, exist_ok=True)
        temp_path = self.upload_directory / f".{uuid.uuid4().hex}{TEMP_SUFFIX}"

        written = 0
        try:
            with open(temp_path, "wb") as buffer:
                while chunk := stream.read(COPY_BUFFER_SIZE):
                    written += len(chunk)
                    if written > self.max_upload_size_bytes:
                        raise DocumentTooLargeError(f"File exceeds the {self.max_upload_size_bytes // (1024 * 1024)} MB limit.")
                    buffer.write(chunk)

            with open(temp_path, "rb") as buffer:
                if buffer.read(len(PDF_SIGNATURE)) != PDF_SIGNATURE:
                    raise InvalidDocumentError("The file is not a valid PDF.")
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

        return temp_path

    def upload(self, filename: str | None, stream: BinaryIO) -> IngestResult:
        """
        Validate, index and store an uploaded PDF.

        The file only replaces an existing upload with the same name once it
        has been indexed successfully; on failure nothing is left on disk.
        """
        name = sanitize_filename(filename)
        temp_path = self._write_temp_file(stream)

        try:
            with self._write_lock:
                # Checked before ingesting, so no embedding is paid for a rejected file.
                self._check_case_conflict(name)
                chunks = self.ingest(temp_path, source=name)
                os.replace(temp_path, self.upload_directory / name)
        finally:
            temp_path.unlink(missing_ok=True)

        logger.info(f"PDF uploaded and indexed: {name} ({chunks} chunks)")

        return IngestResult(filename=name, chunks=chunks)

    def ingest(self, file_path: str | Path, source: str | None = None) -> int:
        """
        Load, split and store document embeddings.

        Chunks previously stored for the same source are replaced, so
        re-uploading a file does not duplicate its content.
        Returns the number of chunks stored.
        """
        file_path = Path(file_path)
        source = source or file_path.name

        logger.info(f"Starting ingestion: {source}")

        documents = self.pdf_service.load(file_path, source=source)
        chunks = self.pdf_service.split(documents)

        if not chunks:
            raise InvalidDocumentError("No text could be extracted from the PDF (it may be a scanned image).")

        self.embedding_service.replace_documents(source, chunks)

        logger.info("Document ingestion completed")

        return len(chunks)

    def list_documents(self) -> list[DocumentInfo]:
        """
        List uploaded files together with the number of indexed chunks.

        Files without chunks and chunks without a file are both reported,
        so inconsistencies are visible and can be cleaned up.
        """
        chunk_counts = self.embedding_service.chunk_counts()
        sizes = {path.name: path.stat().st_size for path in self._uploaded_pdfs()}

        return [
            DocumentInfo(filename=name, size_bytes=sizes.get(name), chunks=chunk_counts.get(name, 0))
            for name in sorted(sizes.keys() | chunk_counts.keys(), key=str.lower)
        ]

    def delete_document(self, filename: str) -> DeleteResult:
        """
        Delete a single document from the upload folder and the vector store.
        """
        path = self._path_for(filename)

        with self._write_lock:
            chunks_deleted = self.embedding_service.delete_documents(path.name)

            # Exact name match: on Windows and macOS path.is_file() would also match
            # a file whose name differs only in letter case.
            file_deleted = path.name in {pdf.name for pdf in self._uploaded_pdfs()}
            if file_deleted:
                path.unlink()

        if not file_deleted and chunks_deleted == 0:
            raise DocumentNotFoundError(f"Document not found: {path.name}")

        logger.info(f"Deleted document {path.name}")

        return DeleteResult(files_deleted=int(file_deleted), chunks_deleted=chunks_deleted)

    def delete_all(self) -> DeleteResult:
        """
        Delete every uploaded PDF and every chunk in the vector store.

        Only the files that list_documents shows are removed: hidden files such
        as .gitkeep and files that are not PDFs are kept, so a misconfigured
        UPLOAD_DIRECTORY cannot wipe unrelated files.
        """
        with self._write_lock:
            chunks_deleted = self.embedding_service.clear()

            files_deleted = 0
            for path in self._uploaded_pdfs():
                path.unlink()
                files_deleted += 1

        logger.info(f"Deleted all documents ({files_deleted} files, {chunks_deleted} chunks)")

        return DeleteResult(files_deleted=files_deleted, chunks_deleted=chunks_deleted)
