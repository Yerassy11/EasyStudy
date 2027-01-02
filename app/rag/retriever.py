import argparse
import asyncio
import math
import sys
from typing import Any, NamedTuple

from langchain_core.documents import Document

from app.config import MAX_DISTANCE, TOP_K
from app.rag.vector_store import get_vector_store


class SearchResult(NamedTuple):
    """Фрагмент лекции и квадрат расстояния L2. Меньше значит ближе."""

    document: Document
    distance: float


def build_metadata_filter(
    sources: list[str] | None = None,
    page_from: int | None = None,
    page_to: int | None = None,
) -> dict[str, Any] | None:
    "Номера страниц PDF начинаются с 1. Обе границы включены."
    if any(page is not None and page < 1 for page in (page_from, page_to)):
        raise ValueError("Number of page should be greater than or equal to 1.")
    if page_from is not None and page_to is not None and page_from > page_to:
        raise ValueError("page_from should be less than or equal to page_to.")

    conditions: list[dict[str, Any]] = []
    if sources is not None:
        if not sources or any(not source.strip() for source in sources):
            raise ValueError("Specify at least one non-empty path to a PDF file.")
        conditions.append({"source": {"$in": sources}})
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
    metadata_filter: dict[str, Any] | None = None,
    max_distance: float | None = MAX_DISTANCE,
) -> list[SearchResult]:
    """Ищет до k фрагментов среди документов, подходящих под metadata_filter.

    Включает результаты с distance <= max_distance.
    """
    query = query.strip()
    if not query:
        raise ValueError("Enter a non-empty query.")
    if k <= 0:
        raise ValueError("The number of results should be greater than zero.")
    if max_distance is not None and (not math.isfinite(max_distance) or max_distance < 0):
        raise ValueError("The distance threshold should be a finite number not less than zero.")

    candidates = get_vector_store().similarity_search_with_score(
        query=query,
        k=k,
        filter=metadata_filter,
    )

    # Сравниваем исходное расстояние. Округление нужно только при выводе.
    return [
        SearchResult(document, distance)
        for document, distance in candidates
        if max_distance is None or distance <= max_distance
    ]


async def asearch_documents(
    query: str,
    k: int = TOP_K,
    metadata_filter: dict[str, Any] | None = None,
    max_distance: float | None = MAX_DISTANCE,
) -> list[SearchResult]:
    "Поиск без блокировки цикла событий, включая первое открытие локальной Chroma"
    return await asyncio.to_thread(
        search_documents, query, k=k, metadata_filter=metadata_filter, max_distance=max_distance
    )


def print_results(results: list[SearchResult], max_distance: float | None) -> None:
    if max_distance is None:
        print("Порог расстояния отключён.")
    else:
        print(f"Порог релевантности: L2^2 <= {max_distance}")

    if not results:
        print("Фрагменты не найдены. Проверьте источник и страницы.")
        if max_distance is not None:
            print("Чтобы увидеть ближайшие фрагменты без порога, добавьте --no-threshold.")
        return

    for index, result in enumerate(results, start=1):
        doc = result.document
        print(f"\n--- Результат {index} ---")
        print(f"Distance (L2^2): {result.distance:.4f}")
        print("Источник:", doc.metadata.get("source"))
        page = doc.metadata.get("page")
        if page is not None:
            print("Страница:", page + 1)
        print(doc.page_content)


def main() -> None:
    parser = argparse.ArgumentParser(description="Семантический поиск по лекциям")
    parser.add_argument("query", nargs="?", help="Текст вопроса")
    parser.add_argument("--source", action="append", help="Путь из поля source. Можно повторять.")
    parser.add_argument("--page-from", type=int, help="Первая страница PDF, начиная с 1")
    parser.add_argument("--page-to", type=int, help="Последняя страница включительно")
    parser.add_argument("-k", type=int, default=TOP_K, help="Максимум результатов")
    threshold = parser.add_mutually_exclusive_group()
    threshold.add_argument(
        "--max-distance", type=float, default=MAX_DISTANCE,
        help="Максимум L2^2 включительно (по умолчанию %(default)s)",
    )
    threshold.add_argument(
        "--no-threshold", dest="max_distance", action="store_const", const=None,
        help="Отключить порог и показать ближайшие фрагменты",
    )
    args = parser.parse_args()

    try:
        filters = build_metadata_filter(args.source, args.page_from, args.page_to)
        question = args.query if args.query is not None else input("Введите вопрос: ")
        results = search_documents(
            question, k=args.k, metadata_filter=filters, max_distance=args.max_distance,
        )
    except ValueError as error:
        parser.error(str(error))

    print_results(results, args.max_distance)


if __name__ == "__main__":
    # Some Windows output encodings cannot represent every PDF symbol.
    sys.stdout.reconfigure(errors="backslashreplace")
    main()
