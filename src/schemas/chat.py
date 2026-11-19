from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("The question must not be empty.")
        return value


class SourceResponse(BaseModel):
    filename: str
    page: int | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceResponse] = []
