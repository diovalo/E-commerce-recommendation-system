import csv
import json
from collections import Counter
from math import log2
from pathlib import Path
from statistics import mean

import pytest

from eval import rescore


def test_ai_pool_and_published_metrics(monkeypatch):
    base = Path(__file__).resolve().parents[1] / "eval"
    monkeypatch.setattr(rescore, "BASE", base)
    monkeypatch.setattr(rescore, "OUT", base / "development")
    labels = rescore.read_labels(rescore.BASE / "judgments.csv", "ai-assisted")
    cases = {
        q["qid"]: q
        for q in map(
            json.loads,
            (rescore.BASE / "queries.jsonl").read_text(encoding="utf-8").splitlines(),
        )
    }
    assert len(labels) == 15
    assert sum(cases[q]["kind"] == "german" for q in labels) == 4
    assert Counter(g for grades in labels.values() for g in grades.values()) == {
        0: 338,
        1: 34,
        2: 105,
    }
    rankings = json.loads((rescore.OUT / "rankings.json").read_text())
    with (rescore.OUT / "pool.csv").open() as stream:
        pool = {
            (r["qid"], r["asin"]) for r in csv.DictReader(stream) if r["qid"] in labels
        }
    assert pool == {(q, a) for q, grades in labels.items() for a in grades}
    assert pool == {
        (key.split("|")[0], a)
        for key, ids in rankings.items()
        if key.split("|")[0] in labels
        for a in ids
    }
    with (rescore.OUT / "benchmark.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 11
    for row in rows:
        assert row["label_source"] == "ai-assisted"
        assert (row["graded_queries"], row["labelled_queries"]) == ("15", "14")
        precision, reciprocal, recall, discounted = [], [], [], []
        for q, grades in labels.items():
            ids = rankings["|".join([q, row["method"], row["cleaner"]])]
            assert len(ids) == len(set(ids)) <= 10
            values = [grades[a] for a in ids]
            hits = [i for i, g in enumerate(values, 1) if g]
            precision.append(len(hits) / 10)
            reciprocal.append(1 / min(hits) if hits else 0)
            if any(grades.values()):
                recall.append(len(hits) / sum(bool(g) for g in grades.values()))
                gains = [0, 1, 3]
                actual = sum(gains[g] / log2(i) for i, g in enumerate(values, 2))
                ideal = sum(
                    gains[g] / log2(i)
                    for i, g in enumerate(sorted(grades.values(), reverse=True)[:10], 2)
                )
                discounted.append(actual / ideal)
        for key, vals in [
            ("precision10", precision),
            ("mrr10_all", reciprocal),
            ("pooled_recall10", recall),
            ("ndcg10", discounted),
        ]:
            assert float(row[key]) == pytest.approx(mean(vals), abs=0.0000051)


def test_rescore_reproduces_saved_reports(tmp_path, monkeypatch):
    base = Path(__file__).resolve().parents[1] / "eval"
    saved = base / "development"
    for filename in ("rankings.json", "pool.csv", "benchmark.json"):
        (tmp_path / filename).write_bytes((saved / filename).read_bytes())
    monkeypatch.setattr(rescore, "BASE", base)
    monkeypatch.setattr(rescore, "OUT", tmp_path)
    rescore.main()
    for filename in (
        "benchmark.csv",
        "benchmark.md",
        "benchmark.json",
        "quality_by_query.csv",
    ):
        assert (saved / filename).read_text(encoding="utf-8") == (
            tmp_path / filename
        ).read_text(encoding="utf-8")


def test_no_mixing_or_duplicate_grades(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("qid,asin,grade,source\nd1,A,2,ai-assisted\n")
    with pytest.raises(ValueError, match="source"):
        rescore.read_labels(path, "human")
    path.write_text("qid,asin,grade\nd1,A,0\nd1,A,1\n")
    with pytest.raises(ValueError, match="duplicate"):
        rescore.read_labels(path, "human")


def test_incomplete_and_all_negative():
    row = {"method": "bm25", "cleaner": "units"}
    pool = {"d1": {"A", "B"}, "d2": {"C"}}
    labels = {"d1": {"A": 2}, "d2": {"C": 0}}
    ranks = {("d2", "bm25", "units"): ["C"]}
    with pytest.raises(ValueError, match="Pool changed"):
        rescore.score([row], pool, ranks, labels, "ai-assisted")
    rescore.score([row], pool, ranks, labels, "human")
    assert row["graded_queries"] == 1 and row["labelled_queries"] == 0
    assert row["precision10"] == row["mrr10_all"] == 0
    assert row["ndcg10"] == "pending"
