from src.services.rag_service import RAGService
from src.services.embedding_service import EmbeddingService
from src.llm.openai_client import OpenAIClient

embedding_service = EmbeddingService()
openai_client = OpenAIClient()

rag_service = RAGService(embedding_service, openai_client)

answer = rag_service.answer("Che cosa contiene questo documento?")

print(answer)