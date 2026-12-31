from langchain_chroma import Chroma

from app.rag.embeddings import get_embeddings
from app.config import CHROMA_PATH, COLLECTION_NAME

def get_vector_store() -> Chroma:

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=CHROMA_PATH
    )

# vector_store = get_vector_store()

# vector_store.add_documents(
#     documents=chunks
# )