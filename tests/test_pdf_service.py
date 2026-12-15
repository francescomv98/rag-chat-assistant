import pytest
from pypdf import PdfWriter
from src.services.errors import InvalidDocumentError
from src.services.pdf_service import PDFService


def test_load_pdf(sample_pdf):
    documents = PDFService().load(str(sample_pdf))

    assert len(documents) == 2
    assert "Python is a programming language." in documents[0].page_content
    assert documents[0].metadata == {"source": "sample.pdf", "page": 0, "total_pages": 2}
    assert documents[1].metadata["page"] == 1


def test_load_pdf_uses_given_source(sample_pdf):
    documents = PDFService().load(sample_pdf, source="original.pdf")

    assert {d.metadata["source"] for d in documents} == {"original.pdf"}


def test_load_invalid_pdf_raises(tmp_path):
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"%PDF-1.4\nthis is not really a pdf")

    with pytest.raises(InvalidDocumentError):
        PDFService().load(broken)


def test_load_password_protected_pdf_raises(sample_pdf, tmp_path):
    writer = PdfWriter(clone_from=sample_pdf)
    writer.encrypt("secret", algorithm="RC4-128")
    protected = tmp_path / "protected.pdf"
    writer.write(protected)

    with pytest.raises(InvalidDocumentError, match="password-protected"):
        PDFService().load(protected)


def test_load_aes_pdf_without_user_password(sample_pdf, tmp_path):
    """
    PDFs that only restrict permissions (empty user password) must be readable.
    AES encryption needs the "cryptography" package.
    """
    writer = PdfWriter(clone_from=sample_pdf)
    writer.encrypt(user_password="", owner_password="owner", algorithm="AES-256")
    restricted = tmp_path / "restricted.pdf"
    writer.write(restricted)

    documents = PDFService().load(restricted)

    assert "Python is a programming language." in documents[0].page_content


def test_split_keeps_metadata(sample_pdf):
    service = PDFService()
    chunks = service.split(service.load(sample_pdf))

    assert len(chunks) >= 2
    assert all(chunk.metadata["source"] == "sample.pdf" for chunk in chunks)
