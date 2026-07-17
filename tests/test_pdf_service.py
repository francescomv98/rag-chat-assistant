from pathlib import Path
from src.services.pdf_service import PDFService

def test_load_pdf():
    pdf_service = PDFService()
    pdf_path = (Path(__file__).parent.parent/"data"/"uploads"/"document.pdf")

    documents = pdf_service.load(str(pdf_path))

    assert len(documents) > 0