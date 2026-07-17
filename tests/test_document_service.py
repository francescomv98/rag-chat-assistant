from pathlib import Path
from src.services.document_service import DocumentService
from src.services.pdf_service import PDFService
from src.services.embedding_service import EmbeddingService

def test_ingest_document(fake_embeddings, fake_vector_store):

    embedding_service = EmbeddingService(fake_embeddings, fake_vector_store)

    document_service = DocumentService(PDFService(), embedding_service)

    pdf_path = (Path(__file__).parent.parent / "data" / "uploads" / "document.pdf")

    document_service.ingest(str(pdf_path))

    assert len(fake_vector_store.documents) > 0