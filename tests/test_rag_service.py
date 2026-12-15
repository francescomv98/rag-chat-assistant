from langchain_core.documents import Document
from src.services.rag_service import NO_DOCUMENTS_ANSWER, RAGService
from tests.conftest import FakeEmbeddingService


def test_answer_returns_llm_response(fake_embedding_service, fake_openai_client):

    rag_service = RAGService(embedding_service=fake_embedding_service, openai_client=fake_openai_client)

    result = rag_service.answer("What is the capital of France?")

    assert result.answer == "Paris is the capital of France."
    assert "Paris is the capital of France." in fake_openai_client.last_prompt
    assert "What is the capital of France?" in fake_openai_client.last_prompt
    assert fake_embedding_service.last_query == "What is the capital of France?"
    assert [(s.filename, s.page) for s in result.sources] == [("france.pdf", 1)]


def test_prompt_has_no_leading_indentation(fake_embedding_service, fake_openai_client):
    RAGService(fake_embedding_service, fake_openai_client).answer("Question?")

    assert not any(line.startswith(" ") for line in fake_openai_client.last_prompt.splitlines())


def test_sources_are_deduplicated(fake_openai_client):
    documents = [
        Document(page_content="a", metadata={"source": "x.pdf", "page": 0}),
        Document(page_content="b", metadata={"source": "x.pdf", "page": 0}),
        Document(page_content="c", metadata={"source": "data\\uploads\\y.pdf", "page": 2})
    ]
    rag_service = RAGService(FakeEmbeddingService(documents), fake_openai_client)

    result = rag_service.answer("Question?")

    assert [(s.filename, s.page) for s in result.sources] == [("x.pdf", 1), ("y.pdf", 3)]


def test_answer_without_documents_skips_llm(fake_openai_client):
    rag_service = RAGService(FakeEmbeddingService(documents=[]), fake_openai_client)

    result = rag_service.answer("Anything?")

    assert result.answer == NO_DOCUMENTS_ANSWER
    assert result.sources == []
    assert fake_openai_client.last_prompt is None


def test_answer_without_documents_skips_embedding(fake_openai_client):
    embedding_service = FakeEmbeddingService(documents=[])

    RAGService(embedding_service, fake_openai_client).answer("Anything?")

    assert embedding_service.last_query is None
