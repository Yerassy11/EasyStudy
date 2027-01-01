import hashlib

from app.config import UPLOAD_PATH
from app.rag.loader import load_pdf
from app.rag.splitter import split_documents
from app.rag.vector_store import get_vector_store


def ingest_documents():
    pdf_files = sorted(UPLOAD_PATH.glob("*.pdf"))

    if not pdf_files:
        print("PDF files not found")
        return

    vector_store = get_vector_store()

    processed_files = set()
    total_chunks = 0

    for file_path in pdf_files:

        file_hash = hashlib.sha256(
            file_path.read_bytes()
        ).hexdigest()

        if file_hash in processed_files:
            print(f"Duplicate skipped: {file_path.name}")
            continue

        processed_files.add(file_hash)

        documents = load_pdf(file_path)
        chunks = split_documents(documents)

        if not chunks:
            continue

        ids = [
            f"{file_hash}_{i}"
            for i in range(len(chunks))
        ]

        batch_size = 16

        for i in range(0, len(chunks), batch_size):
            vector_store.add_documents(
                documents=chunks[i:i + batch_size],
                ids=ids[i:i + batch_size]
            )

        total_chunks += len(chunks)

        print(f"{file_path.name}: {len(chunks)} chunks")

    print(f"Indexed chunks: {total_chunks}")


if __name__ == "__main__":
    ingest_documents()