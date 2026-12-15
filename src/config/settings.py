from pathlib import Path
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    app_name: str = "RAG Chat Assistant"
    app_version: str = "1.0.0"

    upload_directory: Path = Path("data/uploads")
    chroma_directory: Path = Path("chroma_db")
    collection_name: str = "documents"
    max_upload_size_mb: int = Field(default=20, gt=0)

    openai_api_key: SecretStr
    embedding_model: str = "text-embedding-3-small"
    chat_model: str = "gpt-4.1-mini"

    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=200, ge=0)
    top_k: int = Field(default=5, gt=0)

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    @field_validator("openai_api_key")
    @classmethod
    def check_api_key(cls, value: SecretStr) -> SecretStr:
        """
        Reject an empty key at startup instead of failing on the first request.
        """
        key = value.get_secret_value().strip()
        if not key:
            raise ValueError("OPENAI_API_KEY must not be empty. Set it in the .env file (see .env.example).")
        return SecretStr(key)

    @field_validator("upload_directory", "chroma_directory", mode="before")
    @classmethod
    def reject_empty_directory(cls, value, info):
        """
        An empty value would point to the project root, where "delete all"
        would remove the PDFs and Chroma would write its files.
        """
        if str(value).strip() in ("", "."):
            raise ValueError(f"{info.field_name.upper()} must not be empty. Remove the line to use the default.")
        return value

    @field_validator("upload_directory", "chroma_directory")
    @classmethod
    def resolve_relative_to_project(cls, value: Path) -> Path:
        """
        Resolve relative paths against the project root, so the app behaves
        the same regardless of the directory it is started from.
        """
        return value if value.is_absolute() else BASE_DIR / value

    @model_validator(mode="after")
    def check_chunking(self) -> "Settings":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


settings = Settings()
