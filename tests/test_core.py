import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from eval.metrics import metrics
from src.shopsense.search import Engine, Query, clean, eligible, fusion


@pytest.fixture
def tiny():
    return pd.DataFrame(
        [
            dict(title=t, stars=s, price=p, reviews=n, categoryName=c, isBestSeller=b)
            for t, s, p, n, c, b in [
                ("coffee mug 64 GB", 4.8, 20, 50, "Home", True),
                ("coffee mug", 3, 1, 1, "Home", False),
                ("phone case", 4.5, 30, 20, "Electronics", False),
                ("blue tea cup", 4, 90, 10, "Home", True),
                ("dress", 2, 4, 0, "Clothes", False),
            ]
        ]
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"k": 0},
        {"query": " "},
        {"max_price": -1},
        {"min_stars": 5.5},
        {"min_reviews": "42"},
        {"method": "bogus"},
        {"bestseller": 1},
        {"min_price": 4, "max_price": 2},
    ],
)
def test_strict(bad):
    with pytest.raises(ValidationError):
        Query.model_validate({"query": "mug"} | bad)


def test_filters(tiny):
    q = Query(
        query="coffee",
        max_price=25,
        min_reviews=5,
        min_stars=4,
        bestseller=True,
        category="home",
    )
    assert eligible(tiny, q).tolist() == [0]
    assert Engine(tiny).search(q) == [tiny.iloc[0].to_dict()]


def test_clean():
    assert clean("64 GB", "units") == "64gb"
    assert clean("64 GB", "digits") == "64 gb"
    assert clean("64 GB", "original") == "gb"
    assert fusion([1, 2], [3, 2])[0] == 2


def test_metrics():
    assert metrics(["a", "b"], {"a": 0, "b": 2})["mrr10"] == 0.5
    assert metrics(["a"], {"a": 0}) is None
    assert metrics(["a"], {"a": 2, "b": 1})["pooled_recall10"] == 0.5


def test_dense_prefix_and_filter(tiny):
    class Stub:
        def encode(self, q, **kwargs):
            assert q == "query: Tasse"
            return np.array([1.0])

    engine = Engine(tiny)
    engine.dense = (Stub(), np.arange(5)[:, None])
    result = engine.search(Query(query="Tasse", method="dense", category="Home", k=1))
    assert result[0]["title"] == "blue tea cup"
