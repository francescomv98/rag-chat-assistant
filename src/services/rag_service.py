from dataclasses import dataclass, field
from textwrap import dedent
from src.config.settings import settings
from src.utils.logger import logger
from src.utils.sources import source_filename

NO_DOCUMENTS_ANSWER = ("No documents have been indexed yet. Upload a PDF first, then ask your question.")

PROMPT_TEMPLATE = dedent("""\
    You are a helpful AI assistant.

    Answer the question using ONLY the provided context.
    If the answer is not present in the context, say that you don't know.
    Answer in the same language as the question.

    Context:
    {context}

    Question:
    {question}

    Answer:""")


@dataclass
class Source:
    filename: str
    page: int | None


@dataclass
class RAGAnswer:
    answer: str
    sources: list[Source] = field(default_factory=list)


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
        return "\n\n".join(document.page_content for document in documents)

    def _collect_sources(self, documents) -> list[Source]:
        """
        Return the distinct (file, page) pairs of the retrieved chunks, in order.
        Pages are converted to 1-based numbers for display.
        """
        sources: list[Source] = []
        seen = set()

        for document in documents:
            filename = source_filename(document.metadata) or "unknown"
            page = document.metadata.get("page")
            page = page + 1 if isinstance(page, int) else None

            if (filename, page) not in seen:
                seen.add((filename, page))
                sources.append(Source(filename=filename, page=page))

        return sources

    def answer(self, question: str) -> RAGAnswer:
        """
        Answer a user question using retrieved context.
        """
        logger.info(f"Received question ({len(question)} chars)")

        # Checked first: embedding the question would otherwise call OpenAI for nothing.
        if not self.embedding_service.has_documents():
            logger.info("No documents indexed, skipping retrieval")
            return RAGAnswer(answer=NO_DOCUMENTS_ANSWER)

        documents = self.embedding_service.similarity_search(query=question, k=settings.top_k)

        logger.info(f"Retrieved {len(documents)} context documents")

        if not documents:
            return RAGAnswer(answer=NO_DOCUMENTS_ANSWER)

        prompt = PROMPT_TEMPLATE.format(context=self._build_context(documents), question=question)

        logger.info("Generating answer")

        response = self.openai_client.generate(prompt)

        logger.info("Answer generated successfully")

        return RAGAnswer(answer=response, sources=self._collect_sources(documents))
