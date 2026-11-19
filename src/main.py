from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from src.api.routes import router
from src.config.settings import settings
from src.utils.logger import logger

STATIC_DIRECTORY = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="REST API for chatting with uploaded PDF documents using Retrieval-Augmented Generation (RAG)."
)

app.include_router(router)

# Web interface, served at http://localhost:8000/ui/
app.mount("/ui", StaticFiles(directory=STATIC_DIRECTORY, html=True), name="ui")

logger.info("Application initialized.")
