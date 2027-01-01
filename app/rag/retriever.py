import argparse
from typing import Any

from langchain_core.documents import Document

from app.config import TOP_K
from app.rag.vector_store import get_vector_store


def build_metadata_filter(
    sources: list[str] | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
) -> dict[str, Any] | None:
    """Номера страниц PDF начинаются с 1. Обе границы включены."""
    if any(page is not None and page < 1 for page in (page_from, page_to)):
        raise ValueError("Номер страницы должен быть не меньше 1.")
    if page_from is not None and page_to is not None and page_from > page_to:
        raise ValueError("Начальная страница больше конечной.")

    conditions: list[dict[str, Any]] = []
    if sources is not None:
        if not sources or any(not source.strip() for source in sources):
            raise ValueError("Укажите хотя бы один непустой путь к PDF.")
        conditions.append({"source": {"$in": sources}})
    # PyPDFLoader сохраняет индекс страницы с нуля.
    if page_from is not None:
        conditions.append({"page": {"$gte": page_from - 1}})
    if page_to is not None:
        conditions.append({"page": {"$lte": page_to - 1}})

    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def search_documents(
    query: str,
    k: int = TOP_K,
    *,
    metadata_filter: dict[str, Any] | None = None,
) -> list[Document]:
    """Ищет до k фрагментов среди документов, подходящих под фильтр Chroma."""
    query = query.strip()
    if not query:
        raise ValueError("Введите непустой запрос.")
    if k < 1:
        raise ValueError("Количество результатов должно быть положительным.")

    return get_vector_store().similarity_search(
        query=query,
        k=k,
        filter=metadata_filter,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Семантический поиск по лекциям")
    parser.add_argument("query", nargs="?", help="Текст вопроса")
    parser.add_argument("--source", action="append", help="Путь из поля source. Можно повторять.")
    parser.add_argument("--page-from", type=int, help="Первая страница PDF, начиная с 1")
    parser.add_argument("--page-to", type=int, help="Последняя страница включительно")
    parser.add_argument("-k", type=int, default=TOP_K, help="Максимум результатов")
    args = parser.parse_args()

    try:
        filters = build_metadata_filter(args.source, args.page_from, args.page_to)
        question = args.query if args.query is not None else input("Введите вопрос: ")
        results = search_documents(question, args.k, metadata_filter=filters)
    except ValueError as error:
        parser.error(str(error))

    if not results:
        print("Фрагменты не найдены. Проверьте путь к PDF и диапазон страниц.")
    for index, doc in enumerate(results, start=1):
        print(f"\n--- Результат {index} ---")
        print(doc.page_content)
        print("Источник:", doc.metadata.get("source"))
        page = doc.metadata.get("page")
        if page is not None:
            print("Страница:", page + 1)


if __name__ == "__main__":
    main()
