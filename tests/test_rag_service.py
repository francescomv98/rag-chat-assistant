from src.services.rag_service import RAGService

def test_answer_returns_llm_response(fake_embedding_service, fake_openai_client):
    
    rag_service = RAGService(embedding_service=fake_embedding_service, openai_client=fake_openai_client)

    answer = rag_service.answer("What is the capital of France?")

    assert answer == "Paris is the capital of France."
    assert "Paris is the capital of France." in fake_openai_client.last_prompt
    assert "What is the capital of France?" in fake_openai_client.last_prompt
    assert fake_embedding_service.last_query == "What is the capital of France?"