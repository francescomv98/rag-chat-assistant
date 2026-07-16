from fastapi import FastAPI

app = FastAPI(
    title="RAG Chat Assistant",
    description="REST API for chatting with uploaded PDF documents using Retrieval-Augmented Generation (RAG).",
    version="0.1.0"
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the RAG Chat Assistant!"}

@app.get("/health")
def health_check():
    return {"status": "ok"}