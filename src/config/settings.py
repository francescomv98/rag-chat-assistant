from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent

class Settings(BaseSettings):
    app_name: str
    app_version: str
    upload_directory: str
    openai_api_key: str
    embedding_model: str
    chroma_directory: str
    chat_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8"
    )

settings = Settings()