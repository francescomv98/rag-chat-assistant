from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PasswordType, PdfReader
from pypdf.errors import DependencyError
from src.config.settings import settings
from src.services.errors import InvalidDocumentError
from src.utils.logger import logger


class PDFService:

    def load(self, file_path: str | Path, source: str | None = None) -> list[Document]:
        """
        Load the text of each PDF page as a Document.

        `source` is stored in the metadata of each page; it defaults to the
        file name. Pages with no extractable text are skipped.
        """
        file_path = Path(file_path)
        source = source or file_path.name

        logger.info(f"Loading PDF: {file_path}")

        try:
            reader = PdfReader(file_path)
            # Some PDFs are encrypted with an empty password and open without one.
            if reader.is_encrypted and reader.decrypt("") == PasswordType.NOT_DECRYPTED:
                raise InvalidDocumentError("The PDF is password-protected.")
            pages = [page.extract_text() or "" for page in reader.pages]
        except (InvalidDocumentError, DependencyError):
            # A missing optional dependency (such as "cryptography" for AES
            # encryption) is a server problem, not a problem with the file.
            raise
        except Exception as error:
            # pypdf raises many exception types on malformed files (not only
            # PyPdfError): any parsing failure is a problem with the uploaded file.
            raise InvalidDocumentError(f"Unable to read PDF: {error}") from error

        documents = [
            Document(
                page_content=text,
                metadata={"source": source, "page": index, "total_pages": len(pages)}
            )
            for index, text in enumerate(pages)
            if text.strip()
        ]

        logger.info(f"Loaded {len(documents)} pages with text out of {len(pages)}")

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
