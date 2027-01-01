from langchain_chroma import Chroma

from app.config import CHROMA_PATH, COLLECTION_NAME
from app.rag.embedding import get_embeddings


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
