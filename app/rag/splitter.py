from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from langchain_core.documents import Document

from app.config import CHUNK_SIZE, CHUNK_OVERLAP


def split_documents(
    documents: list[Document]
) -> list[Document]:

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # chunks = split_documents(documents)

    # print("Pages:", len(documents))
    # print("Chunks:", len(chunks))

    # print(chunks[0].page_content)
    # print(chunks[0].metadata)
    return splitter.split_documents(documents)

