from functools import lru_cache
from typing import Annotated, Literal

import pandas as pd
from pydantic import Field

from .search import Query, Strict, engine, search_products

ASIN = Annotated[str, Field(pattern="^[A-Z0-9]{10}$")]


class Detail(Strict):
    asin: ASIN


class Similar(Detail):
    method: Literal["tfidf", "w2v"] = "tfidf"


class Compare(Strict):
    asins: list[ASIN] = Field(min_length=2, max_length=4)


class Stats(Strict):
    category: str = Field(min_length=1, max_length=160)


@lru_cache
def legacy():
    from shopsense import catalog

    return catalog(pd.read_csv("models/products.csv")), pd.read_csv(
        "models/recs.csv.gz"
    )


def get_product_details(asin):
    item = Detail(asin=asin)
    df = engine().df
    return df[df.asin == item.asin].to_dict("records")


def compare_products(asins):
    ids = Compare(asins=asins).asins
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate ASIN")
    return [row for a in ids for row in get_product_details(a)]


def find_similar_products(asin, method="tfidf"):
    item = Similar(asin=asin, method=method)
    df, recs = legacy()
    ids = df.index[df.asin == item.asin]
    hits = recs[recs.product_idx.isin(ids) & (recs.method == method)]
    return df.iloc[hits.rec_idx.tolist()].to_dict("records")


def get_category_statistics(category):
    q = Stats(category=category)
    df = engine().df
    rows = df[df.categoryName.str.casefold() == q.category.casefold()]
    if rows.empty:
        return []
    prices = rows.price[rows.price > 0]
    return [
        dict(
            category=rows.categoryName.iloc[0],
            count=len(rows),
            median_price=float(prices.median()) if len(prices) else None,
            mean_stars=round(float(rows.stars.mean()), 2),
        )
    ]


REGISTRY = {
    "search_products": (Query, search_products),
    "get_product_details": (Detail, get_product_details),
    "compare_products": (Compare, compare_products),
    "find_similar_products": (Similar, find_similar_products),
    "get_category_statistics": (Stats, get_category_statistics),
}


def dispatch(name, args):
    schema, func = REGISTRY[name]
    return func(**schema.model_validate(args).model_dump())


def citations(items):
    return [
        {"asin": r["asin"], "url": "https://www.amazon.com/dp/" + r["asin"]}
        for r in items
        if "asin" in r
    ]
