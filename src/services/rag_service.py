from src.utils.logger import logger
from src.config.settings import settings

class RAGService:
    """
    Service responsible for Retrieval-Augmented Generation.
    """

    def __init__(self, embedding_service, openai_client):
        self.embedding_service = embedding_service
        self.openai_client = openai_client

    def _build_context(self, documents) -> str:
        """
        Build the context string from retrieved documents.
        """
        return "\n\n".join(
            document.page_content
            for document in documents
        )
    
    def answer(self, question: str) -> str:
        """
        Answer a user question using retrieved context.
        """
        logger.info(f"Received question: {question}")

        documents = self.embedding_service.similarity_search(query=question, k=settings.top_k)

        logger.info(f"Retrieved {len(documents)} context documents")
        
        context = self._build_context(documents)
        
        prompt = f"""
        You are a helpful AI assistant.

        Answer the question using ONLY the provided context.

        If the answer is not present in the context,
        say that you don't know.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """
        
        logger.info("Generating answer")

        response = self.openai_client.generate(prompt)

        logger.info("Answer generated successfully")

        return response