from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document


def load_pdf(file_path: str | Path) -> list[Document]:
    """Загружает PDF и возвращает по одному Document на каждую страницу."""
    loader = PyPDFLoader(str(file_path), mode="page")
    return loader.load()
def load_pdfs(file_paths: list[str | Path]) -> list[Document]:
    """Загружает несколько PDF и возвращает по одному Document на каждую страницу."""
    documents = []
    for file_path in file_paths:
        documents.extend(load_pdf(file_path))
    return documents
