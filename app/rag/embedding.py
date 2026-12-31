from enum import StrEnum

from langchain_ollama import OllamaEmbeddings

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, TOP_K

from app.rag.loader import load_pdf, load_pdfs

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"

from langchain_ollama import OllamaEmbeddings

from app.config import EMBEDDING_MODEL


def get_embeddings() -> OllamaEmbeddings:
    return OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        dimensions=1024
    )