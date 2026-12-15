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


@pytest.mark.parametrize("key", ["", "   "])
def test_empty_api_key_is_rejected(key):
    with pytest.raises(ValidationError, match="OPENAI_API_KEY must not be empty"):
        Settings(_env_file=None, openai_api_key=key)


def test_api_key_is_stripped():
    settings = Settings(_env_file=None, openai_api_key="  key  ")

    assert settings.openai_api_key.get_secret_value() == "key"



@pytest.mark.parametrize("field", ["upload_directory", "chroma_directory"])
@pytest.mark.parametrize("value", ["", " ", "."])
def test_empty_directory_is_rejected(field, value):
    with pytest.raises(ValidationError, match="must not be empty"):
        Settings(_env_file=None, openai_api_key="key", **{field: value})
