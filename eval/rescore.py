"""Re-score saved development rankings without measuring latency again."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import pandas as pd

from .metrics import metrics

BASE = Path("eval")
OUT = BASE / "development"
HUMAN = Path(".local/human_judgments.csv")
SELECTED = {f"d{i}" for i in (1, 4, 7, 8, 11, 13, 15, 16, 17, 20, 21, 22, 27, 32, 35)}


def read_labels(path, source):
    labels = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            q, a = row["qid"], row["asin"]
            if row["grade"] not in {"0", "1", "2"} or a in labels[q]:
                raise ValueError(f"Bad or duplicate grade for {q}/{a}")
            if row.get("source", "human") != source:
                raise ValueError("Unexpected judgment source")
            labels[q][a] = int(row["grade"])
    if source == "ai-assisted" and set(labels) != SELECTED:
        raise ValueError("Expected the 15 declared development queries")
    return labels


def score(records, pool, rankings, labels, source):
    complete = {}
    for q, grades in sorted(labels.items()):
        candidates = pool.get(q, set())
        if not candidates or set(grades) != candidates:
            if source == "ai-assisted":
                raise ValueError(
                    f"Pool changed for {q}. Review the new candidates first."
                )
            continue
        complete[q] = grades
    details = []
    for row in records:
        method, cleaner = row["method"], row["cleaner"]
        results = []
        for q, grades in complete.items():
            ids = rankings[q, method, cleaner]
            if (
                len(ids) > 10
                or len(ids) != len(set(ids))
                or not set(ids) <= grades.keys()
            ):
                raise ValueError(f"Invalid top ten for {q}")
            hits = sum(grades[a] > 0 for a in ids)
            result = metrics(ids, grades)
            results.append(
                {
                    "qid": q,
                    "method": method,
                    "cleaner": cleaner,
                    "source": source,
                    "returned": len(ids),
                    "pool_size": len(grades),
                    "positives": sum(g > 0 for g in grades.values()),
                    "precision10": hits / 10,
                    "mrr10_all": result["mrr10"] if result else 0,
                    **(
                        result
                        or {"ndcg10": None, "pooled_recall10": None, "mrr10": None}
                    ),
                }
            )
        details.extend(results)
        row["label_source"] = source
        row["graded_queries"] = len(results)
        row["labelled_queries"] = sum(r["positives"] > 0 for r in results)
        for key in ("ndcg10", "pooled_recall10", "mrr10", "precision10", "mrr10_all"):
            values = [r[key] for r in results if r[key] is not None]
            row[key] = round(mean(values), 5) if values else "pending"
    return details


def publish(report, pool, rankings, human=False):
    source = "human" if human else "ai-assisted"
    labels = read_labels(HUMAN if human else BASE / "judgments.csv", source)
    rows = report["results"]
    details = score(rows, pool, rankings, labels, source)
    if human and not details:
        raise ValueError("No complete human pools to publish")
    df = pd.DataFrame(rows)
    pd.DataFrame(details).to_csv(
        OUT / "quality_by_query.csv",
        index=False,
        float_format="%.10g",
        lineterminator="\n",
    )
    df.to_csv(OUT / "benchmark.csv", index=False, lineterminator="\n")
    (OUT / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = [" | ".join(df.columns), " | ".join(["---"] * len(df.columns))]
    table.extend(" | ".join(map(str, row)) for row in df.values)
    (OUT / "benchmark.md").write_text(
        f"# Development retrieval at 10\n\nLabel source: **{source}**. "
        "Timing covers 46 requests per pass. Precision and mrr10_all include every "
        "fully graded query. The original three metrics include only pools with positives. "
        "See the [protocol](../../docs/evaluation.md) and [per-query results](quality_by_query.csv).\n\n"
        + "\n".join(table)
        + "\n",
        encoding="utf-8",
    )


def main():
    report = json.loads((OUT / "benchmark.json").read_text(encoding="utf-8"))
    data = json.loads((OUT / "rankings.json").read_text(encoding="utf-8"))
    rankings = {tuple(k.split("|")): v for k, v in data.items()}
    pool = defaultdict(set)
    with (OUT / "pool.csv").open(encoding="utf-8") as f:
        for pair in csv.DictReader(f):
            pool[pair["qid"]].add(pair["asin"])
    for q in SELECTED:
        if pool[q] != {
            a for (key, _, _), ids in rankings.items() if key == q for a in ids
        }:
            raise ValueError(f"Saved rankings and pool disagree for {q}")
    publish(report, pool, rankings)


if __name__ == "__main__":
    main()
