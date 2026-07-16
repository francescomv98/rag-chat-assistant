from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class PDFService:

    def load(self, file_path: str) -> list[Document]:
        """
        Load PDF Documents.
        """
        loader = PyPDFLoader(str(Path(file_path)))

        documents = loader.load()

        return documents
    
    def split(self, documents: list[Document]) -> list[Document]:
        """
        Split LangChain Documents into smaller chunks.
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        chunks = text_splitter.split_documents(documents)

        return chunks