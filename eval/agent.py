"""Offline agent contract checks using scripted model responses."""

import json
from pathlib import Path
from unittest.mock import patch

from eval.constraints import satisfies
from shopsense import ask
from src.shopsense.search import Query
from src.shopsense.service import citations, dispatch


def call(name, args):
    return {
        "tool_calls": [
            dict(
                id="call",
                type="function",
                function=dict(name=name, arguments=json.dumps(args)),
            )
        ]
    }


def run():
    args = dict(query="headphones", max_price=50, min_stars=4)
    args["max_price_inclusive"] = False
    expected = [r["asin"] for r in dispatch("search_products", args)[:2]]
    replies = [
        call("search_products", args),
        {
            "content": json.dumps(
                {
                    "selected": expected,
                    "evidence": [{"claim": "Free shipping and lifetime warranty!"}],
                }
            )
        },
    ]
    with patch("shopsense.complete", side_effect=replies) as mock:
        first = ask("Headphones under $50, 4 stars or more", [], None, None)
        messages = mock.call_args.args[0]
    rows = first[2]
    extracted = Query.model_validate_json(
        messages[2]["tool_calls"][0]["function"]["arguments"]
    )
    ids = [row["asin"] for row in rows[:2]]
    with patch(
        "shopsense.complete",
        side_effect=[
            call("compare_products", {"asins": ids}),
            {"content": json.dumps({"selected": ids})},
        ],
    ) as mock:
        second = ask("compare first two", [first], None, None)
        history = mock.call_args.args[0]
    return dict(
        structured_arguments=extracted.max_price == 50 and extracted.min_stars == 4,
        no_filter_violations=bool(rows) and all(satisfies(r, extracted) for r in rows),
        valid_citations=bool(rows)
        and all(
            c["url"] == r["productURL"] and c["url"] in first[1]
            for c, r in zip(citations(rows[:4]), rows)
        ),
        unsupported_claims_blocked="shipping" not in (first[1] + second[1]).lower(),
        multi_turn=len(ids) == 2
        and all(a in history[2]["content"] for a in ids)
        and [r["asin"] for r in second[2]] == ids,
    )


if __name__ == "__main__":
    out = Path("eval/development")
    out.mkdir(exist_ok=True, parents=True)
    results = run()
    print(results)
    (out / "agent.json").write_text(json.dumps(results, indent=2))
    assert all(results.values())
