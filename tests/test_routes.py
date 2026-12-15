import pytest
from fastapi.testclient import TestClient
from src.api.dependencies import get_document_service, get_rag_service
from src.llm.openai_client import GroundedAnswer
from src.main import app
from src.services.rag_service import RAGService


@pytest.fixture
def client(document_service, fake_embedding_service, fake_openai_client):
    """
    Test client wired to in-memory fakes: no OpenAI calls, no real Chroma DB,
    uploads go to a temporary directory.
    """
    app.dependency_overrides[get_document_service] = lambda: document_service
    app.dependency_overrides[get_rag_service] = lambda: RAGService(fake_embedding_service, fake_openai_client)

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def upload(client, path, name=None, content_type="application/pdf"):
    with open(path, "rb") as file:
        return client.post("/upload", files={"file": (name or path.name, file, content_type)})


def test_root(client):
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == { "message": "Welcome to the RAG Chat Assistant!" }


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200

    assert response.json() == { "status": "ok" }


def test_ui_is_served(client):
    response = client.get("/ui")

    assert response.status_code == 200
    assert "<title>RAG Chat Assistant</title>" in response.text


def test_upload_list_and_delete(client, sample_pdf, upload_directory):
    response = upload(client, sample_pdf, "report.pdf")
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["status"] == "indexed"
    assert body["chunks"] > 0

    documents = client.get("/documents").json()
    assert [d["filename"] for d in documents] == ["report.pdf"]

    response = client.delete("/documents/report.pdf")
    assert response.status_code == 200
    assert response.json() == {"files_deleted": 1, "chunks_deleted": body["chunks"], "status": "deleted"}
    assert client.get("/documents").json() == []


def test_upload_accepts_generic_content_type(client, sample_pdf):
    response = upload(client, sample_pdf, content_type="application/octet-stream")

    assert response.status_code == 200


def test_upload_rejects_non_pdf(client, tmp_path):
    text_file = tmp_path / "notes.pdf"
    text_file.write_text("not a pdf")

    response = upload(client, text_file)

    assert response.status_code == 400


def test_upload_rejects_wrong_extension(client, sample_pdf):
    response = upload(client, sample_pdf, "notes.txt")

    assert response.status_code == 400


def test_upload_name_differing_only_in_case_returns_409(client, sample_pdf):
    upload(client, sample_pdf, "Report.pdf")

    response = upload(client, sample_pdf, "report.pdf")

    assert response.status_code == 409


def test_delete_missing_document_returns_404(client):
    response = client.delete("/documents/missing.pdf")

    assert response.status_code == 404


def test_delete_all_documents(client, sample_pdf, upload_directory):
    upload(client, sample_pdf, "a.pdf")
    upload(client, sample_pdf, "b.pdf")

    response = client.delete("/documents")

    assert response.status_code == 200
    assert response.json()["files_deleted"] == 2
    assert client.get("/documents").json() == []
    assert (upload_directory / ".gitkeep").exists()


def test_chat(client):
    response = client.post("/chat", json={"question": "What is the capital of France?"})

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Paris is the capital of France.",
        "sources": [{"filename": "france.pdf", "page": 1}],
    }


@pytest.mark.parametrize("question", ["", "   "])
def test_chat_rejects_empty_question(client, question):
    response = client.post("/chat", json={"question": question})

    assert response.status_code == 422


def test_chat_out_of_scope_question_has_no_sources(client, fake_openai_client):
    fake_openai_client.reply = GroundedAnswer(answer="Italy.", answered_from_context=False)
    fake_openai_client.text = "I can only answer questions about the uploaded documents."

    response = client.post("/chat", json={"question": "Who won the 2006 World Cup?"})

    assert response.status_code == 200
    assert response.json() == {"answer": "I can only answer questions about the uploaded documents.", "sources": []}
