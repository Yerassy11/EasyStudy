from threading import Lock

from langchain_chroma import Chroma

from app.config import CHROMA_PATH, COLLECTION_NAME
from app.rag.embedding import get_embeddings


_store: Chroma | None = None
_init_lock = Lock()


def get_vector_store() -> Chroma:
    """Один клиент на процесс. Блокировка не охватывает сами запросы."""
    global _store
    with _init_lock:
        if _store is None:
            _store = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=get_embeddings(),
                persist_directory=CHROMA_PATH,
            )
        return _store
