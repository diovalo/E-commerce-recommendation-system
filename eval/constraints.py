"""Scalar evaluation oracle independent of vectorized retrieval masks."""


def satisfies(row, q):
    for field in ("price", "stars"):
        x = row[field]
        if field == "price" and q.max_price is not None and x <= 0:
            return False
        for side in ("min", "max"):
            key = f"{side}_{field}"
            bound = getattr(q, key)
            if bound is None:
                continue
            if x == bound and not getattr(q, key + "_inclusive"):
                return False
            if side == "min" and x < bound:
                return False
            if side == "max" and x > bound:
                return False
    return (
        row["reviews"] >= q.min_reviews
        and (not q.category or row["categoryName"].casefold() == q.category.casefold())
        and (q.bestseller is None or bool(row["isBestSeller"]) == q.bestseller)
    )
