from src.services.document_service import DocumentService

document_service = DocumentService()

document_service.ingest("data/uploads/document.pdf")

print("Documento indicizzato correttamente")