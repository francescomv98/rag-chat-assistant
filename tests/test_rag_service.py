import pytest
from langchain_core.documents import Document
from src.llm.openai_client import GroundedAnswer
from src.services.rag_service import (ANSWER_SYSTEM_PROMPT, NO_DOCUMENTS_ANSWER, OUT_OF_SCOPE_ANSWER,
                                      TRANSLATE_SYSTEM_PROMPT, RAGService)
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
    assert "answered_from_context to false" in system_prompt
    assert "language of the question" in system_prompt
    assert "Question?" not in system_prompt


def test_prompts_have_no_leading_indentation(fake_embedding_service, fake_openai_client):
    RAGService(fake_embedding_service, fake_openai_client).answer("Question?")

    for prompt in (fake_openai_client.last_system_prompt, fake_openai_client.last_user_prompt):
        assert not any(line.startswith(" ") for line in prompt.splitlines())


def test_out_of_scope_question_gets_translated_default_without_sources(fake_embedding_service):
    """
    The model's own text is ignored: it could contain outside knowledge.
    """
    leaked = "L'Italia ha vinto i mondiali del 2006, ma posso rispondere solo sui documenti."
    client = FakeOpenAIClient(reply=GroundedAnswer(answer=leaked, answered_from_context=False),
                              text='"Posso rispondere solo a domande sui documenti caricati."')

    result = RAGService(fake_embedding_service, client).answer("Chi ha vinto i mondiali del 2006?")

    assert result.answer == "Posso rispondere solo a domande sui documenti caricati."
    assert result.sources == []
    assert client.last_system_prompt == TRANSLATE_SYSTEM_PROMPT.format(message=OUT_OF_SCOPE_ANSWER)
    assert client.last_user_prompt == "Chi ha vinto i mondiali del 2006?"


def test_empty_out_of_scope_answer_gets_translated_default(fake_embedding_service):
    """
    An empty answer, as returned after a safety refusal, gets the default reply in the language of the question.
    """
    client = FakeOpenAIClient(reply=GroundedAnswer(answer=" ", answered_from_context=False), text="Risposta predefinita.")

    result = RAGService(fake_embedding_service, client).answer("Domanda?")

    assert result.answer == "Risposta predefinita."
    assert result.sources == []
    assert client.last_system_prompt == TRANSLATE_SYSTEM_PROMPT.format(message=OUT_OF_SCOPE_ANSWER)
    assert client.last_user_prompt == "Domanda?"


def test_empty_out_of_scope_answer_falls_back_to_english(fake_embedding_service):
    client = FakeOpenAIClient(reply=GroundedAnswer(answer="", answered_from_context=False), text="")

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
    assert client.last_system_prompt == TRANSLATE_SYSTEM_PROMPT.format(message=NO_DOCUMENTS_ANSWER)
    assert NO_DOCUMENTS_ANSWER in client.last_system_prompt
    assert client.last_user_prompt == "Di cosa parla il documento?"


@pytest.mark.parametrize("client", [FakeOpenAIClient(error=RuntimeError("OpenAI is down")), FakeOpenAIClient(text="  ")])
def test_answer_without_documents_falls_back_to_english(client):
    result = RAGService(FakeEmbeddingService(documents=[]), client).answer("Anything?")

    assert result.answer == NO_DOCUMENTS_ANSWER
    assert result.sources == []


def test_safety_refusal_becomes_an_empty_out_of_context_answer(monkeypatch):
    """
    OpenAIClient turns a refusal by the OpenAI API into an answer RAGService can handle.
    """
    from langchain_openai.chat_models.base import OpenAIRefusalError
    from src.llm.openai_client import OpenAIClient

    class RefusingModel:
        def invoke(self, messages):
            raise OpenAIRefusalError("I'm sorry, I can't assist with that.")

    client = OpenAIClient()
    monkeypatch.setattr(client, "grounded_llm", RefusingModel())

    assert client.generate_grounded("system", "user") == GroundedAnswer(answer="", answered_from_context=False)


def test_empty_answer_from_context_is_treated_as_out_of_scope(fake_embedding_service):
    client = FakeOpenAIClient(reply=GroundedAnswer(answer="", answered_from_context=True), text="Risposta predefinita.")

    result = RAGService(fake_embedding_service, client).answer("Domanda?")

    assert result.answer == "Risposta predefinita."
    assert result.sources == []
