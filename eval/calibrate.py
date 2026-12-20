"""Probe-only calibration. No human relevance labels are created."""

import json

from src.shopsense.abstention import fit
from src.shopsense.index import version
from src.shopsense.search import Engine, Query

from .run_eval import OUT, queries


def main():
    e = Engine()
    positive = (
        e.df.title[e.df.title.str.len() <= 200].sample(12, random_state=42).tolist()
    )
    negative = [r["query"] for r in queries("no_match")]
    report = dict(
        revision=version(),
        cleaner=e.mode,
        methods={},
        purpose="Exact-title and impossible-intent probes only. No human grades.",
    )
    for method in ("dense", "hybrid"):
        scores = [
            e.search(Query(method=method, query=text), confidence_only=True)
            for text in positive + negative
        ]
        report["methods"][method] = fit(
            scores[: len(positive)], scores[len(positive) :]
        )
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "probe_calibration.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
