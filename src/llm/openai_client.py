from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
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

        return response.content