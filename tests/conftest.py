import os

# Must run before any "src" import: the settings are loaded when
# src.config.settings is first imported, and the key is required.
os.environ.setdefault("OPENAI_API_KEY", "test-key")

import uuid
from pathlib import Path
import pytest
from langchain_core.documents import Document
from src.llm.openai_client import GroundedAnswer
from src.services.document_service import DocumentService
from src.services.embedding_service import EmbeddingService
from src.services.pdf_service import PDFService
from src.utils.sources import source_filename


def make_pdf(path: Path, pages: list[str]) -> Path:
    """
    Write a minimal valid PDF with one line of text per page.
    """
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for i, text in enumerate(pages):
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))

    output = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output += b"%d 0 obj\n%s\nendobj\n" % (number, body)

    xref = len(output)
    output += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    output += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    output += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)

    path.write_bytes(bytes(output))
    return path


class FakeEmbeddings:
    """
    Fake embedding model for tests.
    """

    def embed_documents(self, texts):
        return [
            [0.1, 0.2, 0.3]
            for _ in texts
        ]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    """
    In-memory stand-in for ChromaClient.
    """

    def __init__(self):
        self.items: dict[str, Document] = {}

    @property
    def documents(self) -> list[Document]:
        return list(self.items.values())

    def add_documents(self, documents):
        ids = [uuid.uuid4().hex for _ in documents]
        self.items.update(zip(ids, documents))
        return ids

    def similarity_search(self, query, k=4):
        return self.documents[:k]

    def get_ids_by_filename(self, filename):
        return [i for i, d in self.items.items() if source_filename(d.metadata) == filename]

    def delete_ids(self, ids):
        for chunk_id in ids:
            self.items.pop(chunk_id, None)

    def chunk_counts(self):
        counts = {}
        for document in self.items.values():
            name = source_filename(document.metadata)
            counts[name] = counts.get(name, 0) + 1
        return counts

    def count(self):
        return len(self.items)

    def is_empty(self):
        return not self.items

    def reset(self):
        self.items.clear()


class FakeEmbeddingService:
    """
    Fake embedding service for tests.
    """
    def __init__(self, documents=None):
        self.last_query = None
        self.documents = documents if documents is not None else [
            Document(
                page_content="Paris is the capital of France.",
                metadata={"source": "france.pdf", "page": 0},
            )
        ]

    def has_documents(self):
        return bool(self.documents)

    def similarity_search(self, query: str, k: int = 4):
        self.last_query = query
        return self.documents[:k]


class FakeOpenAIClient:
    """
    Fake OpenAI client for tests.

    `reply` is returned by generate_grounded, `text` by generate. Set `error`
    to make every call raise it.
    """

    def __init__(self, reply=None, text="Posso rispondere solo a domande sui documenti caricati.", error=None):
        self.reply = reply or GroundedAnswer(answer="Paris is the capital of France.", answered_from_context=True)
        self.text = text
        self.error = error
        self.last_system_prompt = None
        self.last_user_prompt = None
        self.calls = 0

    def _record(self, system_prompt, user_prompt):
        self.calls += 1
        self.last_system_prompt = system_prompt
        self.last_user_prompt = user_prompt
        if self.error:
            raise self.error

    def generate(self, system_prompt: str, user_prompt: str):
        self._record(system_prompt, user_prompt)
        return self.text

    def generate_grounded(self, system_prompt: str, user_prompt: str):
        self._record(system_prompt, user_prompt)
        return self.reply


@pytest.fixture
def fake_embeddings():
    return FakeEmbeddings()


@pytest.fixture
def fake_vector_store():
    return FakeVectorStore()


@pytest.fixture
def fake_embedding_service():
    return FakeEmbeddingService()


@pytest.fixture
def fake_openai_client():
    return FakeOpenAIClient()


@pytest.fixture
def sample_pdf(tmp_path):
    return make_pdf(
        tmp_path / "sample.pdf",
        ["Python is a programming language.", "Paris is the capital of France."]
    )


@pytest.fixture
def upload_directory(tmp_path):
    directory = tmp_path / "uploads"
    directory.mkdir()
    (directory / ".gitkeep").touch()
    return directory


@pytest.fixture
def document_service(fake_embeddings, fake_vector_store, upload_directory):
    return DocumentService(
        PDFService(),
        EmbeddingService(fake_embeddings, fake_vector_store),
        upload_directory=upload_directory,
        max_upload_size_bytes=1024 * 1024
    )
