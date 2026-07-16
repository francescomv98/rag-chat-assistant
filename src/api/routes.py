from fastapi import APIRouter
from src.utils.logger import logger
from fastapi import UploadFile, File, HTTPException
from src.services.document_service import DocumentService

router = APIRouter()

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
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed."
        )

    file_path = DocumentService.save_pdf(file)

    logger.info(f"PDF uploaded: {file.filename}")

    return {
        "filename": file.filename,
        "path": file_path
    }