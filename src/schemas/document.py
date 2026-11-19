from pydantic import BaseModel


class DocumentResponse(BaseModel):
    filename: str
    size_bytes: int | None = None
    chunks: int


class DeleteResponse(BaseModel):
    files_deleted: int
    chunks_deleted: int
    status: str = "deleted"
