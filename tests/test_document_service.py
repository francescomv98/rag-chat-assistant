import io
import pytest
from src.services.document_service import sanitize_filename
from src.services.errors import (DocumentConflictError, DocumentNotFoundError, DocumentTooLargeError,
                                 InvalidDocumentError)
from tests.conftest import make_pdf


def visible_files(directory):
    return sorted(p.name for p in directory.iterdir() if not p.name.startswith("."))


def test_ingest_document(document_service, fake_vector_store, sample_pdf):
    chunks = document_service.ingest(str(sample_pdf))

    assert chunks > 0
    assert len(fake_vector_store.documents) == chunks


def test_upload_saves_and_indexes(document_service, fake_vector_store, sample_pdf, upload_directory):
    result = document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))

    assert result.filename == "report.pdf"
    assert result.chunks == len(fake_vector_store.documents)
    assert visible_files(upload_directory) == ["report.pdf"]
    assert fake_vector_store.chunk_counts() == {"report.pdf": result.chunks}
    assert not list(upload_directory.glob("*.part"))


def test_reupload_replaces_chunks_instead_of_duplicating(document_service, fake_vector_store, sample_pdf):
    first = document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))
    document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))

    assert len(fake_vector_store.documents) == first.chunks


def test_upload_strips_directories_from_filename(document_service, sample_pdf, upload_directory):
    result = document_service.upload("../../evil.pdf", io.BytesIO(sample_pdf.read_bytes()))

    assert result.filename == "evil.pdf"
    assert (upload_directory / "evil.pdf").is_file()
    assert not (upload_directory.parent.parent / "evil.pdf").exists()


@pytest.mark.parametrize("filename", [None, "", "notes.txt", "..", ".hidden.pdf", "dir/", "what?.pdf", "a<b>.pdf", "dir/a:b.pdf", "bad\x00name.pdf", "x" * 252 + ".pdf"])
def test_sanitize_filename_rejects_bad_names(filename):
    with pytest.raises(InvalidDocumentError):
        sanitize_filename(filename)


@pytest.mark.parametrize("filename, expected", [("a/b/c.pdf", "c.pdf"), ("C:\\Users\\x\\c.PDF", "c.PDF")])
def test_sanitize_filename_keeps_base_name(filename, expected):
    assert sanitize_filename(filename) == expected


def test_upload_rejects_non_pdf_content(document_service, upload_directory):
    with pytest.raises(InvalidDocumentError):
        document_service.upload("fake.pdf", io.BytesIO(b"hello, I am a text file"))

    assert list(upload_directory.iterdir()) == [upload_directory / ".gitkeep"]


def test_upload_rejects_large_file(document_service, upload_directory):
    big = io.BytesIO(b"%PDF-" + b"0" * (2 * 1024 * 1024))

    with pytest.raises(DocumentTooLargeError):
        document_service.upload("big.pdf", big)

    assert visible_files(upload_directory) == []


def test_upload_without_text_leaves_nothing_behind(document_service, fake_vector_store, tmp_path, upload_directory):
    blank = make_pdf(tmp_path / "blank.pdf", [""])

    with pytest.raises(InvalidDocumentError):
        document_service.upload("blank.pdf", io.BytesIO(blank.read_bytes()))

    assert visible_files(upload_directory) == []
    assert fake_vector_store.documents == []


def test_failed_reupload_keeps_previous_version(document_service, fake_vector_store, sample_pdf, upload_directory):
    first = document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))

    with pytest.raises(InvalidDocumentError):
        document_service.upload("report.pdf", io.BytesIO(b"%PDF-1.4 broken"))

    assert (upload_directory / "report.pdf").read_bytes() == sample_pdf.read_bytes()
    assert len(fake_vector_store.documents) == first.chunks


def test_list_documents(document_service, sample_pdf, upload_directory):
    document_service.upload("a.pdf", io.BytesIO(sample_pdf.read_bytes()))
    (upload_directory / "orphan.pdf").write_bytes(b"%PDF-")

    documents = {d.filename: d for d in document_service.list_documents()}

    assert set(documents) == {"a.pdf", "orphan.pdf"}
    assert documents["a.pdf"].chunks > 0
    assert documents["a.pdf"].size_bytes == sample_pdf.stat().st_size
    assert documents["orphan.pdf"].chunks == 0


def test_delete_document(document_service, fake_vector_store, sample_pdf, upload_directory):
    a = document_service.upload("a.pdf", io.BytesIO(sample_pdf.read_bytes()))
    b = document_service.upload("b.pdf", io.BytesIO(sample_pdf.read_bytes()))

    result = document_service.delete_document("a.pdf")

    assert result.files_deleted == 1
    assert result.chunks_deleted == a.chunks
    assert visible_files(upload_directory) == ["b.pdf"]
    assert fake_vector_store.chunk_counts() == {"b.pdf": b.chunks}


def test_delete_document_with_legacy_source_path(document_service, fake_vector_store):
    from langchain_core.documents import Document

    fake_vector_store.add_documents([Document(page_content="old", metadata={"source": "data\\uploads\\old.pdf"})])

    result = document_service.delete_document("old.pdf")

    assert result.chunks_deleted == 1
    assert fake_vector_store.documents == []


def test_delete_missing_document_raises(document_service):
    with pytest.raises(DocumentNotFoundError):
        document_service.delete_document("missing.pdf")


def test_delete_all(document_service, fake_vector_store, sample_pdf, upload_directory):
    document_service.upload("a.pdf", io.BytesIO(sample_pdf.read_bytes()))
    document_service.upload("b.pdf", io.BytesIO(sample_pdf.read_bytes()))
    total_chunks = len(fake_vector_store.documents)

    result = document_service.delete_all()

    assert result.files_deleted == 2
    assert result.chunks_deleted == total_chunks
    assert fake_vector_store.documents == []
    assert (upload_directory / ".gitkeep").exists()
    assert visible_files(upload_directory) == []


def test_delete_all_keeps_files_that_are_not_pdfs(document_service, sample_pdf, upload_directory):
    document_service.upload("a.pdf", io.BytesIO(sample_pdf.read_bytes()))
    (upload_directory / "notes.txt").write_text("keep me")

    result = document_service.delete_all()

    assert result.files_deleted == 1
    assert visible_files(upload_directory) == ["notes.txt"]


def test_upload_rejects_name_differing_only_in_case(document_service, fake_vector_store, sample_pdf, upload_directory):
    first = document_service.upload("Report.pdf", io.BytesIO(sample_pdf.read_bytes()))

    with pytest.raises(DocumentConflictError):
        document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))

    assert visible_files(upload_directory) == ["Report.pdf"]
    assert fake_vector_store.chunk_counts() == {"Report.pdf": first.chunks}
    assert not list(upload_directory.glob("*.part"))


def test_delete_matches_the_file_name_exactly(document_service, fake_vector_store, sample_pdf, upload_directory):
    """
    Stale chunks stored under a name in different case are deleted without
    touching the file of the other name (on Windows and macOS is_file() would match it).
    """
    from langchain_core.documents import Document

    document_service.upload("report.pdf", io.BytesIO(sample_pdf.read_bytes()))
    fake_vector_store.add_documents([Document(page_content="old", metadata={"source": "Report.pdf"})])

    result = document_service.delete_document("Report.pdf")

    assert result.files_deleted == 0
    assert result.chunks_deleted == 1
    assert visible_files(upload_directory) == ["report.pdf"]
