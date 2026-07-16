from fastapi import FastAPI
from src.config.settings import settings
from src.utils.logger import logger

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="REST API for chatting with uploaded PDF documents using Retrieval-Augmented Generation (RAG)."
)

logger.info("Application initialized.")

@app.get("/")
def read_root():
    logger.info("Root endpoint called.")
    return {"message": "Welcome to the RAG Chat Assistant!"}

@app.get("/health")
def health_check():
    logger.info("Health check endpoint called.")
    return {"status": "ok"}