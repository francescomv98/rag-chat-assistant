from fastapi import APIRouter, UploadFile, File, HTTPException
from langchain_openai import OpenAIEmbeddings
from src.utils.logger import logger
from src.services.document_service import DocumentService
from src.services.pdf_service import PDFService
from src.services.embedding_service import EmbeddingService
from src.vectorstore.chroma_client import ChromaClient
from src.config.settings import settings
from src.schemas.chat import ChatRequest, ChatResponse
from src.services.rag_service import RAGService
from src.llm.openai_client import OpenAIClient
from src.schemas.upload import UploadResponse

router = APIRouter()

# Shared application dependencies
embeddings = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openai_api_key)
vector_store = ChromaClient(embeddings)
embedding_service = EmbeddingService(embeddings, vector_store)

# Services
document_service = DocumentService(PDFService(), embedding_service)
rag_service = RAGService(embedding_service, OpenAIClient())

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

@router.post("/upload", response_model=UploadResponse)
def upload_document(file: UploadFile = File(...)):

    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")
    
    try:
        file_path = document_service.save_pdf(file)
        document_service.ingest(file_path)

        logger.info(f"PDF uploaded and indexed: {file.filename}")    
    except Exception as e:
        logger.error(f"Unable to process uploaded PDF. Error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Unable to process PDF."
        )
    
    return UploadResponse(
        filename=file.filename,
        path=file_path,
        status="indexed"
    )

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    
    try:
        answer = rag_service.answer(request.question)    
    except Exception as e:
        logger.error(f"Unable to generate answer. Error: {e}")

        raise HTTPException(
            status_code=500,
            detail="Unable to generate answer."
        )
    
    return ChatResponse(
        answer=answer
    )