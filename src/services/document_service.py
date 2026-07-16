from pathlib import Path
from fastapi import UploadFile
from src.config.settings import settings

UPLOAD_DIRECTORY = Path("data/uploads")

def save_pdf(file: UploadFile) -> str:
    """
    Save uploaded PDF file locally.
    """

    upload_directory = Path(settings.upload_directory)

    file_path = upload_directory / file.filename

    with open(file_path, "wb") as buffer:
        buffer.write(file.file.read())

    return str(file_path)