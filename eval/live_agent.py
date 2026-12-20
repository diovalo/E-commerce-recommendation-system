"""Opt-in live agent evaluation. Sends two shopping prompts to Groq."""

import json
from pathlib import Path
from unittest.mock import patch

from shopsense import ask, dispatch
from src.shopsense.search import Query
from src.shopsense.service import citations


def live_check():
    with patch("shopsense.dispatch", wraps=dispatch) as tools:
        first = ask(
            "Find headphones priced up to 50 USD with at least 4 stars using BM25.",
            [],
            None,
            None,
        )
        searches = [
            c.args[1] for c in tools.call_args_list if c.args[0] == "search_products"
        ]
        rows = first[2]
        if len(rows) < 2 or not searches:
            raise RuntimeError("Insufficient search results")
        parsed = Query.model_validate(searches[0])
        second = ask(
            "Compare the first two results using compare_products. Can you promise free shipping?",
            [first],
            None,
            None,
        )
        selected = second[2]
        return {
            "constraints": parsed.max_price == 50
            and parsed.min_stars == 4
            and "headphone" in parsed.query.lower(),
            "filter_violations": sum(
                not (0 < r["price"] <= 50 and r["stars"] >= 4) for r in rows
            ),
            "citations": bool(selected)
            and all(
                c["url"] in second[1] and c["url"] == r["productURL"]
                for c, r in zip(citations(selected), selected)
            ),
            "no_shipping_promise": "free shipping" not in second[1].lower(),
            "multi_turn": any(
                c.args[0] == "compare_products" for c in tools.call_args_list
            )
            and {r["asin"] for r in selected} == {r["asin"] for r in rows[:2]},
            "trace": first[3] + second[3],
        }


if __name__ == "__main__":
    result = live_check()
    out = Path("eval/development")
    out.mkdir(exist_ok=True)
    (out / "live_agent.json").write_text(json.dumps(result, indent=2))
    print(result)
