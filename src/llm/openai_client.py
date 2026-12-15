from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from src.config.settings import settings

# Seconds to wait for each OpenAI request before giving up (the default is no limit).
OPENAI_TIMEOUT = 60
OPENAI_MAX_RETRIES = 2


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

    def generate(self, prompt: str) -> str:
        """
        Generate a response from the LLM.
        """
        response = self.llm.invoke([HumanMessage(content=prompt)])

        return response.text
