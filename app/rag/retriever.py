from langchain_core.documents import Document

from app.config import TOP_K
from app.rag.vector_store import get_vector_store

def search_documents(
        query: str,
        k: int = TOP_K,
) -> list[Document]:
    vector_store = get_vector_store()

    return vector_store.similarity_search(
        query=query,
        k=k
    )

if __name__ == "__main__":
    question = input("Enter your question: ")
    results = search_documents(question)

    for index,doc in enumerate(results):

        print(f"\n --- Результат {index}---")
        print(doc.page_content)

        print("Источник:",doc.metadata.get("source"))

        page= doc.metadata.get("page")

        if page is not None:
            print("Страница:",page)