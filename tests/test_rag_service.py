import pytest
from langchain_core.documents import Document
from src.llm.openai_client import GroundedAnswer
from src.services.rag_service import (ANSWER_SYSTEM_PROMPT, NO_DOCUMENTS_ANSWER, NO_DOCUMENTS_SYSTEM_PROMPT,
                                      OUT_OF_SCOPE_ANSWER, RAGService)
from tests.conftest import FakeEmbeddingService, FakeOpenAIClient


def test_answer_returns_llm_response(fake_embedding_service, fake_openai_client):

    rag_service = RAGService(embedding_service=fake_embedding_service, openai_client=fake_openai_client)

    result = rag_service.answer("What is the capital of France?")

    assert result.answer == "Paris is the capital of France."
    assert "Paris is the capital of France." in fake_openai_client.last_user_prompt
    assert "What is the capital of France?" in fake_openai_client.last_user_prompt
    assert fake_embedding_service.last_query == "What is the capital of France?"
    assert [(s.filename, s.page) for s in result.sources] == [("france.pdf", 1)]


def test_rules_are_in_the_system_prompt(fake_embedding_service, fake_openai_client):
    RAGService(fake_embedding_service, fake_openai_client).answer("Question?")

    system_prompt = fake_openai_client.last_system_prompt
    assert system_prompt == ANSWER_SYSTEM_PROMPT
    assert OUT_OF_SCOPE_ANSWER in system_prompt
    assert "language of the question" in system_prompt
    assert "Question?" not in system_prompt


def test_prompts_have_no_leading_indentation(fake_embedding_service, fake_openai_client):
    RAGService(fake_embedding_service, fake_openai_client).answer("Question?")

    for prompt in (fake_openai_client.last_system_prompt, fake_openai_client.last_user_prompt):
        assert not any(line.startswith(" ") for line in prompt.splitlines())


def test_out_of_scope_answer_has_no_sources(fake_embedding_service):
    refusal = "Posso rispondere solo a domande sui documenti caricati."
    client = FakeOpenAIClient(reply=GroundedAnswer(answer=f'"{refusal}"', answered_from_context=False))

    result = RAGService(fake_embedding_service, client).answer("Chi ha vinto i mondiali del 2006?")

    assert result.answer == refusal
    assert result.sources == []


def test_empty_out_of_scope_answer_falls_back_to_default(fake_embedding_service):
    client = FakeOpenAIClient(reply=GroundedAnswer(answer=" ", answered_from_context=False))

    result = RAGService(fake_embedding_service, client).answer("Anything?")

    assert result.answer == OUT_OF_SCOPE_ANSWER


def test_sources_are_deduplicated(fake_openai_client):
    documents = [
        Document(page_content="a", metadata={"source": "x.pdf", "page": 0}),
        Document(page_content="b", metadata={"source": "x.pdf", "page": 0}),
        Document(page_content="c", metadata={"source": "data\\uploads\\y.pdf", "page": 2})
    ]
    rag_service = RAGService(FakeEmbeddingService(documents), fake_openai_client)

    result = rag_service.answer("Question?")

    assert [(s.filename, s.page) for s in result.sources] == [("x.pdf", 1), ("y.pdf", 3)]


def test_answer_without_documents_is_translated_without_retrieval():
    embedding_service = FakeEmbeddingService(documents=[])
    client = FakeOpenAIClient(text="«Posso rispondere solo a domande sui documenti caricati.»")

    result = RAGService(embedding_service, client).answer("Di cosa parla il documento?")

    assert result.answer == "Posso rispondere solo a domande sui documenti caricati."
    assert result.sources == []
    assert embedding_service.last_query is None
    assert client.last_system_prompt == NO_DOCUMENTS_SYSTEM_PROMPT
    assert NO_DOCUMENTS_ANSWER in client.last_system_prompt
    assert client.last_user_prompt == "Di cosa parla il documento?"


@pytest.mark.parametrize("client", [FakeOpenAIClient(error=RuntimeError("OpenAI is down")), FakeOpenAIClient(text="  ")])
def test_answer_without_documents_falls_back_to_english(client):
    result = RAGService(FakeEmbeddingService(documents=[]), client).answer("Anything?")

    assert result.answer == NO_DOCUMENTS_ANSWER
    assert result.sources == []
