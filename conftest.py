"""Offline suite runs from a disposable catalog. Full-index tests retain repository cwd."""

import json

import pandas as pd
import pytest

from src.shopsense.service import engine, legacy


@pytest.fixture(autouse=True)
def isolated(request, tmp_path, monkeypatch):
    monkeypatch.delenv("SHOPSENSE_CALIBRATION", raising=False)
    monkeypatch.setenv("SHOPSENSE_MODE", "public")
    monkeypatch.setenv("SHOPSENSE_QUOTA_DB", str(tmp_path / "quota.sqlite3"))
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr("shopsense.dotenv_values", lambda *a, **kw: {})
    if request.node.path.name == "test_index.py":
        yield
        return
    monkeypatch.chdir(tmp_path)
    for folder in ("models", "data"):
        (tmp_path / folder).mkdir()
    titles = ["headphones blue", "headphones red", "laptop silver", "phone case"] + [
        f"desk lamp {i}" for i in range(8)
    ]
    frame = pd.DataFrame(
        [
            dict(
                asin=f"T{i:09}",
                title=t,
                price=20 + i,
                stars=4.5,
                reviews=10 + i,
                categoryName="Demo",
                category_id=1,
                listPrice=40,
                isBestSeller=False,
                boughtInLastMonth=1,
                imgUrl="",
                productURL=f"https://www.amazon.com/dp/T{i:09}",
            )
            for i, t in enumerate(titles)
        ]
    )
    frame["imgUrl"] = "fixture"
    frame.to_csv("data/sample_products.csv", index=False)
    frame[["title", "categoryName"]].to_csv("models/products.csv", index=False)
    pd.DataFrame(
        [
            dict(
                product_idx=i,
                rec_idx=(i + j) % len(frame),
                method=m,
                score=0.9 - j / 100,
            )
            for i in range(len(frame))
            for j in range(1, 11)
            for m in ("tfidf", "w2v")
        ]
    ).to_csv("models/recs.csv.gz", index=False)
    (tmp_path / "models/meta.json").write_text(
        json.dumps(dict(n_products=len(frame), w2v_vocab_size=12))
    )
    engine.cache_clear()
    legacy.cache_clear()
    yield
    engine.cache_clear()
    legacy.cache_clear()
