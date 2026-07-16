from fastapi import FastAPI
from src.config.settings import settings
from src.utils.logger import logger
from src.api.routes import router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="REST API for chatting with uploaded PDF documents using Retrieval-Augmented Generation (RAG)."
)

app.include_router(router)

logger.info("Application initialized.")