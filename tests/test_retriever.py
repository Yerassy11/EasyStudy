import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag import retriever


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [[float(text), 0.0] for text in texts]

    def embed_query(self, text):
        return [0.0, 0.0]


@pytest.fixture(scope="module")
def store():
    db = Chroma(collection_name="test_filters", embedding_function=TestEmbeddings())
    db.add_texts(
        ["0", "1", "2", "3", "4"],
        metadatas=[
            {"source": "b.pdf", "page": 1},
            {"source": "a.pdf", "page": 0},
            {"source": "a.pdf", "page": 1},
            {"source": "a.pdf", "page": 2},
            {"source": "a.pdf", "page": 3},
        ],
    )
    yield db
    db.delete_collection()


@pytest.mark.parametrize("sources,start,end,k,expected", [
    (None, None, None, 1, ["0"]),
    (["a.pdf"], None, None, 1, ["1"]),
    (["a.pdf"], 2, 3, 4, ["2", "3"]),
    (["a.pdf", "b.pdf"], 2, 2, 4, ["0", "2"]),
    (None, None, 1, 4, ["1"]),
    (None, 4, None, 4, ["4"]),
    (["missing.pdf"], None, None, 4, []),
])
def test_filtered_search(monkeypatch, store, sources, start, end, k, expected):
    monkeypatch.setattr(retriever, "get_vector_store", lambda: store)
    filters = retriever.build_metadata_filter(sources, start, end)
    results = retriever.search_documents("query", k, metadata_filter=filters, max_distance=None)
    assert [doc.page_content for doc, _ in results] == expected
    assert [distance for _, distance in results] == [float(x) ** 2 for x in expected]


@pytest.mark.parametrize("args", [(None, 0), (None, 3, 2), (None, None, -1), ([],), ([" "],)])
def test_invalid_filters(args):
    with pytest.raises(ValueError):
        retriever.build_metadata_filter(*args)


@pytest.mark.parametrize("limit,expected", [(None, ["2", "3"]), (4.0, ["2"]), (3.99, [])])
def test_combined_search(monkeypatch, store, limit, expected):
    monkeypatch.setattr(retriever, "get_vector_store", lambda: store)
    filters = retriever.build_metadata_filter(["a.pdf"], 2, 3)
    results = retriever.search_documents("query", 4, filters, limit)
    assert [doc.page_content for doc, _ in results] == expected


@pytest.mark.parametrize("kwargs", [
    {"query": " "}, {"query": "q", "k": 0},
    *[{"query": "q", "max_distance": d} for d in (-1, float("inf"), float("nan"))],
])
def test_invalid_search(kwargs):
    with pytest.raises(ValueError):
        retriever.search_documents(**kwargs)


def test_cli(monkeypatch, store, capsys):
    monkeypatch.setattr(retriever, "get_vector_store", lambda: store)
    args = ["retriever", "query", "--source", "a.pdf", "--page-from", "2", "-k", "1"]
    monkeypatch.setattr("sys.argv", args + ["--max-distance", "0"])
    retriever.main()
    output = capsys.readouterr().out
    assert "Фрагменты не найдены" in output and "--no-threshold" in output
    monkeypatch.setattr("sys.argv", args + ["--no-threshold"])
    retriever.main()
    output = capsys.readouterr().out
    assert "4.0000" in output and "Страница: 2" in output
    assert "Порог расстояния отключён" in output


def test_zero_distance_and_named_fields(monkeypatch, store):
    monkeypatch.setattr(retriever, "get_vector_store", lambda: store)
    results = retriever.search_documents("query", max_distance=0)
    assert len(results) == 1
    result = results[0]
    assert result.distance == 0.0
    assert result.document.page_content == "0"
    assert tuple(result) == (result.document, result.distance)


def test_threshold_before_rounding(monkeypatch):
    class Store:
        def similarity_search_with_score(self, **kwargs):
            return [
                (Document(page_content="at limit"), 0.97),
                (Document(page_content="above limit"), 0.97001),
            ]

    monkeypatch.setattr(retriever, "get_vector_store", Store)
    results = retriever.search_documents("query", max_distance=0.97)
    assert [result.document.page_content for result in results] == ["at limit"]


def test_cli_default_threshold(monkeypatch, store, capsys):
    monkeypatch.setattr(retriever, "get_vector_store", lambda: store)
    monkeypatch.setattr("sys.argv", ["retriever", "query", "-k", "4"])
    retriever.main()
    output = capsys.readouterr().out
    assert f"L2^2 <= {retriever.MAX_DISTANCE}" in output
    assert output.count("Distance (L2^2)") == sum(
        distance <= retriever.MAX_DISTANCE for distance in [0, 1, 4, 9]
    )
