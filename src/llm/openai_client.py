from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_openai.chat_models.base import OpenAIRefusalError
from pydantic import BaseModel, Field
from src.config.settings import settings
from src.utils.logger import logger

# Seconds to wait for each OpenAI request before giving up (the default is no limit).
OPENAI_TIMEOUT = 60
OPENAI_MAX_RETRIES = 2


class GroundedAnswer(BaseModel):
    """
    Structured answer of the model: the text, and whether it comes from the documents.
    """

    answer: str = Field(description="The reply to show to the user, in the language of the question.")
    answered_from_context: bool = Field(
        description="True only if the reply answers the question using the provided document excerpts. "
                    "False if the reply is the message for questions that cannot be answered from them."
    )


class OpenAIClient:
    """
    Wrapper around the OpenAI chat model.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            temperature=0,
            timeout=OPENAI_TIMEOUT,
            max_retries=OPENAI_MAX_RETRIES
        )
        self.grounded_llm = self.llm.with_structured_output(GroundedAnswer)

    @staticmethod
    def _messages(system_prompt: str, user_prompt: str) -> list:
        # The instructions go in a system message, separate from the user's text,
        # so the question and the documents can't easily override them.
        return [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """
        Generate a plain text response.
        """
        response = self.llm.invoke(self._messages(system_prompt, user_prompt))

        return response.text

    def generate_grounded(self, system_prompt: str, user_prompt: str) -> GroundedAnswer:
        """
        Generate an answer together with whether it is based on the provided context.

        If OpenAI refuses the request for safety reasons, the result is an empty
        answer not based on the context, so the caller gives its default reply.
        """
        try:
            return self.grounded_llm.invoke(self._messages(system_prompt, user_prompt))
        except OpenAIRefusalError as error:
            logger.info(f"The model refused to answer: {error}")
            return GroundedAnswer(answer="", answered_from_context=False)
