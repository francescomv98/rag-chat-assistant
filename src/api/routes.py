from dataclasses import asdict
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from src.api.dependencies import get_document_service, get_rag_service
from src.schemas.chat import ChatRequest, ChatResponse
from src.schemas.document import DeleteResponse, DocumentResponse
from src.schemas.upload import UploadResponse
from src.services.document_service import DocumentService
from src.services.errors import (DocumentConflictError, DocumentError, DocumentNotFoundError, DocumentTooLargeError)
from src.services.rag_service import RAGService
from src.utils.logger import logger

router = APIRouter()


def to_http_error(error: DocumentError) -> HTTPException:
    """
    Map a document error to the matching HTTP status code.
    """
    if isinstance(error, DocumentNotFoundError):
        status_code = 404
    elif isinstance(error, DocumentTooLargeError):
        status_code = 413
    elif isinstance(error, DocumentConflictError):
        status_code = 409
    else:
        status_code = 400

    return HTTPException(status_code=status_code, detail=str(error))


@router.get("/")
def read_root():

    logger.debug("Root endpoint called.")
    return { "message": "Welcome to the RAG Chat Assistant!" }


@router.get("/health")
def health_check():

    logger.debug("Health check endpoint called.")
    return { "status": "ok" }


@router.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...), document_service: DocumentService = Depends(get_document_service)):
    try:
        result = document_service.upload(file.filename, file.file)
    except DocumentError as error:
        logger.warning(f"Rejected upload {file.filename!r}: {error}")
        raise to_http_error(error) from error
    except Exception as error:
        logger.exception(f"Unable to process uploaded PDF: {error}")
        raise HTTPException(status_code=500, detail="Unable to process PDF.") from error

    return UploadResponse(filename=result.filename, chunks=result.chunks, status="indexed")


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(document_service: DocumentService = Depends(get_document_service)):
    return [DocumentResponse(**asdict(info)) for info in document_service.list_documents()]


@router.delete("/documents/{filename}", response_model=DeleteResponse)
def delete_document(filename: str, document_service: DocumentService = Depends(get_document_service)):
    """
    Delete one document from the uploads folder and the vector database.
    """
    try:
        result = document_service.delete_document(filename)
    except DocumentError as error:
        raise to_http_error(error) from error

    return DeleteResponse(**asdict(result))


@router.delete("/documents", response_model=DeleteResponse)
def delete_all_documents(document_service: DocumentService = Depends(get_document_service)):
    """
    Delete every document from the uploads folder and the vector database.
    """
    return DeleteResponse(**asdict(document_service.delete_all()))


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, rag_service: RAGService = Depends(get_rag_service)):

    try:
        result = rag_service.answer(request.question)
    except Exception as error:
        logger.exception(f"Unable to generate answer: {error}")
        raise HTTPException(status_code=500, detail="Unable to generate answer.") from error

    return ChatResponse(
        answer=result.answer,
        sources=[asdict(source) for source in result.sources]
    )
