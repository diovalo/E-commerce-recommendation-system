import re
from functools import cached_property, lru_cache
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .index import ROOT, encoder, read_data, version

METHODS = ("tfidf", "word2vec", "bm25", "dense", "hybrid")
CLEANERS = ("original", "digits", "units")


class Strict(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Query(Strict):
    query: str = Field(min_length=1, max_length=200)
    method: Literal["tfidf", "word2vec", "bm25", "dense", "hybrid"] = "bm25"
    cleaner: Literal["original", "digits", "units"] = "units"
    min_price: float = Field(0, ge=0)
    max_price: float | None = Field(None, ge=0)
    min_stars: float = Field(0, ge=0, le=5)
    max_stars: float = Field(5, ge=0, le=5)
    min_price_inclusive: bool = True
    max_price_inclusive: bool = True
    min_stars_inclusive: bool = True
    max_stars_inclusive: bool = True
    min_reviews: int = Field(0, ge=0)
    category: str | None = Field(None, min_length=1, max_length=160)
    bestseller: bool | None = None
    k: int = Field(10, ge=1, le=50)

    @model_validator(mode="after")
    def valid_range(self):
        if self.max_price is not None and self.max_price < self.min_price:
            raise ValueError("Invalid price range")
        if self.min_stars > self.max_stars:
            raise ValueError("Invalid rating range")
        return self


def clean(text, mode):
    text = text.lower()
    if mode == "original":
        import string

        text = re.sub(f"[{re.escape(string.punctuation)}0-9]", " ", text)
    elif mode == "digits":
        text = re.sub(r"[\W_]+", " ", text)
    else:
        text = re.sub(r"(\d),(\d)", r"\1.\2", text)
        text = re.sub(
            r"(\d)\s+(gb|tb|mb|kg|ml|mm|cm|hz|inch|oz|mah|w|l)\b", r"\1\2", text
        )
        text = " ".join(re.findall(r"\d+(?:\.\d+)?[a-z]+|\d+\.\d+|[^\W_]+", text))
    return " ".join(text.split())


def eligible(df, q):
    mask = df.reviews >= q.min_reviews
    for field, col in (("price", df.price), ("stars", df.stars)):
        for side in ("min", "max"):
            key = side + "_" + field
            value = getattr(q, key)
            if value is None:
                continue
            if field == "price" and side == "max":
                mask &= col > 0
            strict = col > value if side == "min" else col < value
            mask &= strict | ((col == value) & getattr(q, key + "_inclusive"))
    if q.category:
        mask &= df.categoryName.str.casefold() == q.category.casefold()
    if q.bestseller is not None:
        mask &= df.isBestSeller == q.bestseller
    return np.flatnonzero(mask)


def ranked(ids, scores, positive=True):
    keep = scores > 0 if positive else np.isfinite(scores)
    return ids[keep][np.argsort(-scores[keep], kind="stable")]


def fusion(*lists):
    scores = {}
    for items in lists:
        for rank, i in enumerate(items[:100], 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def mean_vector(tokens, wv):
    found = [wv[t] for t in tokens if t in wv]
    if not found:
        return np.zeros(wv.vector_size, dtype=np.float32)
    vec = np.mean(found, axis=0)
    return vec / max(np.linalg.norm(vec), 1e-8)


class Engine:
    def __init__(self, df=None, mode="units"):
        self.df = read_data() if df is None else df.reset_index(drop=True)
        self.mode = mode

    @cached_property
    def corpus(self):
        return [clean(t, self.mode).split() for t in self.df.title]

    @cached_property
    def bm25(self):
        from rank_bm25 import BM25Okapi

        return BM25Okapi(self.corpus)

    @cached_property
    def tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(
            analyzer=str.split, sublinear_tf=True, dtype=np.float32
        )
        return vectorizer, vectorizer.fit_transform(" ".join(t) for t in self.corpus)

    @cached_property
    def word2vec(self):
        from gensim.models import Word2Vec

        wv = Word2Vec(
            self.corpus,
            vector_size=100,
            window=5,
            min_count=1,
            workers=1,
            seed=42,
            epochs=5,
        ).wv
        return wv, np.stack([mean_vector(t, wv) for t in self.corpus])

    @cached_property
    def dense(self):
        try:
            vectors = np.load(ROOT / (version() + ".npy"), mmap_mode="r")
            if vectors.shape != (len(self.df), 384):
                raise ValueError
            return encoder(), vectors
        except (OSError, ValueError, ImportError) as exc:
            raise RuntimeError(
                "E5 unavailable. Download the model and finish indexing."
            ) from exc

    def search(self, q, *, confidence_only=False):
        from .abstention import threshold

        dense_scores = None
        ids = eligible(self.df, q)
        if not len(ids):
            return []
        text = clean(q.query, self.mode)

        def rank(method):
            nonlocal dense_scores
            if method == "bm25":
                scores = self.bm25.get_scores(text.split())[ids]
            elif method == "tfidf":
                v, x = self.tfidf
                scores = (x[ids] @ v.transform([text]).T).toarray().ravel()
            elif method == "word2vec":
                wv, x = self.word2vec
                scores = x[ids] @ mean_vector(text.split(), wv)
            else:
                model, x = self.dense
                vec = model.encode(
                    "query: " + q.query,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                dense_scores = x[ids] @ vec
                return ranked(ids, dense_scores, False)
            return ranked(ids, scores)

        order = (
            fusion(rank("bm25"), rank("dense"))
            if q.method == "hybrid"
            else rank(q.method)
        )
        if dense_scores is not None and order is not None and len(order):
            confidence = float(dense_scores[np.searchsorted(ids, order[0])])
            if confidence_only:
                return confidence
            import os

            if os.getenv("SHOPSENSE_CALIBRATION") and confidence < threshold(
                q.method, self.mode, version()
            ):
                return []
        return self.df.iloc[list(order[: q.k])].to_dict("records")


@lru_cache(maxsize=3)
def engine(mode="units"):
    return Engine(mode=mode)


def search_products(**args):
    from .safety import charge

    q = Query.model_validate(args)
    charge("SEARCH")
    return engine(q.cleaner).search(q)
