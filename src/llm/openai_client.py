from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from src.config.settings import settings


class OpenAIClient:
    """
    Wrapper around the OpenAI chat model.
    """

    def __init__(self):
        self.llm = ChatOpenAI(
            model=settings.chat_model,
            api_key=settings.openai_api_key,
            temperature=0
        )

    def generate(self, prompt: str) -> str:
        """
        Generate a response from the LLM.
        """
        response = self.llm.invoke([HumanMessage(content=prompt)])

        # `.text` always returns a string, even when `.content` is a list of parts.
        return response.text
