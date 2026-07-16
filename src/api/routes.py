from fastapi import APIRouter
from src.utils.logger import logger
from fastapi import UploadFile, File, HTTPException
from src.services.document_service import DocumentService
from src.schemas.chat import ChatRequest, ChatResponse
from src.services.rag_service import RAGService
from src.services.embedding_service import EmbeddingService
from src.llm.openai_client import OpenAIClient

router = APIRouter()
document_service = DocumentService()
rag_service = RAGService(EmbeddingService(), OpenAIClient())

@router.get("/")
def read_root():
    logger.info("Root endpoint called.")
    return {
        "message": "Welcome to the RAG Chat Assistant!"
    }


@router.get("/health")
def health_check():
    logger.info("Health check endpoint called.")
    return {
        "status": "ok"
    }

@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_path = document_service.save_pdf(file)
    document_service.ingest(file_path)

    logger.info( f"PDF uploaded and indexed: {file.filename}")

    return {
        "filename": file.filename,
        "path": file_path,
        "status": "indexed"
    }

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    answer = rag_service.answer(request.question)

    return ChatResponse(
        answer=answer
    )