import pytest
from pydantic import ValidationError

from src.config.settings import BASE_DIR, Settings


def test_relative_paths_resolve_to_project_root():
    settings = Settings(_env_file=None, openai_api_key="key", upload_directory="data/uploads")

    assert settings.upload_directory == BASE_DIR / "data" / "uploads"
    assert settings.chroma_directory == BASE_DIR / "chroma_db"


def test_chunk_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, openai_api_key="key", chunk_size=100, chunk_overlap=100)
