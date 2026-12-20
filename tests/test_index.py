"""Optional full integration tests, enabled when local artifacts are present."""

import numpy as np
import pytest

from src.shopsense.index import MODEL, ROOT, collection, read_data, version
from src.shopsense.search import METHODS, Query, engine

pytestmark = pytest.mark.skipif(
    not __import__("pathlib").Path("data/sample_products.csv").exists()
    or not (MODEL / "revision").exists()
    or not (ROOT / (version() + ".npy")).exists(),
    reason="Full local E5 index not built",
)


def test_persistent_index():
    frame = read_data()
    db = collection()
    assert db.count() == len(frame) == 48347
    matrix = np.load(ROOT / (version() + ".npy"), mmap_mode="r")
    assert np.isfinite(matrix).all()
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-4)
    for i in [0, len(frame) // 2, len(frame) - 1]:
        row = frame.iloc[i].to_dict()
        hit = db.get(
            ids=[row["asin"]], include=["metadatas", "documents", "embeddings"]
        )
        assert hit["metadatas"][0] == row
        assert hit["documents"][0] == "passage: " + row["title"]
        assert np.allclose(matrix[i], hit["embeddings"][0])


@pytest.mark.parametrize("method", METHODS)
def test_all_methods(method):
    q = Query(
        query="headphones", method=method, max_price=50, min_stars=4, min_reviews=1, k=5
    )
    results = engine().search(q)
    assert results and len(results) <= 5
    assert all(
        0 < r["price"] <= 50 and r["stars"] >= 4 and r["reviews"] >= 1 for r in results
    )
    assert all(len(r) == 12 for r in results)


def test_german():
    assert engine().search(Query(query="kabellose Kopfhörer", method="dense"))
