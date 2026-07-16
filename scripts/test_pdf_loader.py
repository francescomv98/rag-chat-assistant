from src.services.pdf_service import PDFService

pdf_service = PDFService()

documents = pdf_service.load("data/uploads/document.pdf")

chunks = pdf_service.split(documents)

print(f"Pagine: {len(documents)}")

print(f"Chunk: {len(chunks)}")

print("\n=== Primo chunk ===\n")

print(chunks[0].page_content)

print("\n=== Metadata ===")

print(chunks[0].metadata)