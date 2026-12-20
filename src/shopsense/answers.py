"""Model-selected IDs and checked evidence. No generated prose is rendered."""

import json
import re
from typing import Literal

from pydantic import Field, ValidationError

from .search import Strict
from .service import ASIN


class Selection(Strict):
    selected: list[ASIN] = Field(max_length=50)
    evidence: list[dict] = Field(default_factory=list, max_length=50)


class Evidence(Strict):
    asin: ASIN
    field: Literal["price", "stars", "reviews"]
    value: float


def render(content, candidates, stats, language, explain):
    de = language == "de"
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError):
        parsed = None
    # Backward compatibility only for a bare, delimited list. Prose cannot select products.
    if isinstance(content, str) and re.fullmatch(
        r"\s*[A-Z0-9]{10}(?:[\s,]+[A-Z0-9]{10})*\s*", content
    ):
        parsed = re.findall(r"[A-Z0-9]{10}", content)
    if isinstance(parsed, list):
        parsed = {"selected": parsed}
    try:
        selection = Selection.model_validate(parsed)
    except ValidationError:
        selection = Selection(selected=[])
    rows = [candidates[a] for a in dict.fromkeys(selection.selected) if a in candidates]
    reasons = {}
    if explain:
        for obj in selection.evidence:
            try:
                ev = Evidence.model_validate(obj)
            except ValidationError:
                continue
            row = candidates.get(ev.asin)
            if not row or ev.value != row[ev.field] or ev.value <= 0:
                continue
            values = [r[ev.field] for r in candidates.values() if r[ev.field] > 0]
            best = min(values) if ev.field == "price" else max(values)
            if ev.value == best and len(set(values)) > 1:
                reasons[ev.asin] = (
                    {
                        "price": "Niedrigster bekannter Preis",
                        "stars": "Höchste Sternebewertung",
                        "reviews": "Meiste Bewertungen",
                    }[ev.field]
                    + " unter den gefundenen Produkten."
                    if de
                    else {
                        "price": "Lowest known price",
                        "stars": "Highest star rating",
                        "reviews": "Most reviews",
                    }[ev.field]
                    + " among the retrieved products."
                )
    lines = list(stats)
    for row in rows:
        a = row["asin"]
        price = (
            f"${row['price']:.2f}"
            if row["price"]
            else ("Preis unbekannt" if de else "price unavailable")
        )
        lines.append(
            f"[{a}](https://www.amazon.com/dp/{a}) · {price} · {row['stars']}/5 · {row['reviews']:,} "
            + ("Bewertungen" if de else "reviews")
        )
        if a in reasons:
            lines.append(reasons[a])
    if not lines:
        lines.append(
            "Kein passendes Produkt ausgewählt."
            if de
            else "No verified product selected. Try a different query."
        )
    lines.append(
        "Preise und Bewertungen von 2023. Bestand und Lieferung unbekannt."
        if de
        else "Prices and ratings are historical (2023). Current stock and delivery are unknown."
    )
    return "\n\n".join(lines), rows


def boundaries(prompt, args):
    """Override ambiguous planner defaults for explicit single-sided bounds."""
    for match in re.finditer(
        r"\b(under|below|up to|at most|above|over|at least|unter|bis zu|über|mindestens)\s*(\$|USD\s*)?(\d+(?:[.,]\d+)?)\s*(stars?|sterne?n?|USD|\$)?",
        prompt,
        re.I,
    ):
        op, currency, number, unit = match.groups()
        op = op.lower()
        if not currency and not unit:
            continue
        key = "stars" if (unit or "").lower().startswith("st") else "price"
        side = (
            "min"
            if op in ("above", "over", "at least", "über", "mindestens")
            else "max"
        )
        field = side + "_" + key
        args[field] = float(number.replace(",", "."))
        args[field + "_inclusive"] = op in (
            "up to",
            "at most",
            "at least",
            "bis zu",
            "mindestens",
        )
    return args
