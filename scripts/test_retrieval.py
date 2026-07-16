from src.services.embedding_service import EmbeddingService

embedding_service = EmbeddingService()

documents = embedding_service.similarity_search("Cosa viene descritto nel documento?", k=3)

for index, document in enumerate(documents):
    print(f"\n--- RESULT {index + 1} ---")
    print(f"Source: {document.metadata.get('source')}")
    print(f"Page: {document.metadata.get('page')}")
    print(document.page_content[:300])