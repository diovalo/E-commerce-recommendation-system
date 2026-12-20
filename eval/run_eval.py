"""Run from repository root with python -m eval.run_eval."""

import argparse
import json
import os
import pickle
import platform
import random
from importlib.metadata import version as package_version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.shopsense.index import ROOT, version
from src.shopsense.search import METHODS, Engine, Query

from .constraints import satisfies
from .metrics import metrics

BASE = Path("eval")
OUT = BASE / "development"


def queries(split):
    return [
        json.loads(line)
        for line in (BASE / (split + ".jsonl")).read_text(encoding="utf8").splitlines()
    ]


def size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def schedule(cases, repeats, seed):
    rng = random.Random(seed)
    for rep in range(repeats):
        batch = list(cases)
        rng.shuffle(batch)
        for case in batch:
            yield rep, case


def run(methods=METHODS, *, repeats=3, warmups=2, seed=42):
    if repeats < 1 or warmups < 1:
        raise ValueError("Positive counts required")
    OUT.mkdir(exist_ok=True, parents=True)
    samples = []
    cases = queries("queries") + queries("no_match")
    metadata = dict(
        python=platform.python_version(),
        platform=platform.platform(),
        cpu=platform.processor(),
        architecture=platform.machine(),
        logical_processors=os.cpu_count(),
        repeats=repeats,
        warmups=warmups,
        seed=seed,
        versions={
            k: package_version(k)
            for k in (
                "numpy",
                "pandas",
                "scikit-learn",
                "gensim",
                "rank-bm25",
                "torch",
                "sentence-transformers",
                "chromadb",
            )
        },
        calibration=bool(os.getenv("SHOPSENSE_CALIBRATION")),
        index=version(),
    )
    ROOT.mkdir(exist_ok=True)
    records = []
    pool = {}
    rankings = {}
    labels = pd.read_csv(BASE / "judgments.csv", dtype={"asin": str})
    for cleaner in ("units", "original", "digits"):
        engine = Engine(mode=cleaner)
        costs = {}
        for method in methods:
            if cleaner != "units" and method in ("dense", "hybrid"):
                continue
            if method == "dense":
                meta = json.loads((ROOT / (version() + ".json")).read_text())
                costs[method] = (
                    meta["seconds"],
                    size(ROOT / "chroma")
                    + (ROOT / (version() + ".npy")).stat().st_size,
                )
            elif method == "hybrid":
                costs[method] = tuple(map(sum, zip(costs["dense"], costs["bm25"])))
            else:
                engine.__dict__.pop("corpus", None)
                start = perf_counter()
                index = getattr(engine, method)
                seconds = perf_counter() - start
                path = ROOT / f"{method}-{cleaner}.pkl"
                with path.open("wb") as file:
                    pickle.dump(index, file, protocol=5)
                costs[method] = (seconds, path.stat().st_size)
            for split in ("queries",):
                elapsed = []
                violations = 0
                for i in range(warmups):
                    engine.search(
                        Query(
                            query=cases[i % len(cases)]["query"],
                            method=method,
                            cleaner=cleaner,
                        )
                    )
                for rep, case in schedule(cases, repeats, seed):
                    qid = case["qid"]
                    q = Query(
                        method=method,
                        cleaner=cleaner,
                        **{k: v for k, v in case.items() if k not in ("qid", "kind")},
                    )
                    start = perf_counter()
                    rows = engine.search(q)
                    elapsed.append(1000 * (perf_counter() - start))
                    ids = [r["asin"] for r in rows]
                    count = sum(not satisfies(r, q) for r in rows)
                    violations += count
                    samples.append(
                        dict(
                            method=method,
                            cleaner=cleaner,
                            kind=case["kind"],
                            qid=qid,
                            repeat=rep,
                            ms=elapsed[-1],
                            violations=count,
                            empty=int(not rows),
                        )
                    )
                    pool.setdefault(qid, set()).update(ids)
                    rankings[(qid, method, cleaner)] = ids
                seconds, storage = costs[method]
                records.append(
                    dict(
                        split=split,
                        method=method,
                        cleaner=cleaner,
                        n=len(cases),
                        p50_ms=round(float(np.median(elapsed)), 3),
                        p95_ms=round(float(np.percentile(elapsed, 95)), 3),
                        build_s=round(seconds, 3),
                        bytes=storage,
                        violations=violations,
                    )
                )
                print(records[-1], flush=True)
    pd.DataFrame(
        [(q, a) for q, ids in pool.items() for a in sorted(ids)],
        columns=["qid", "asin"],
    ).to_csv(OUT / "pool.csv", index=False)
    (OUT / "rankings.json").write_text(
        json.dumps({"|".join(k): v for k, v in rankings.items()})
    )
    for row in records:
        values = []
        for case in cases:
            qid = case["qid"]
            grades = labels[labels.qid == qid].set_index("asin").grade.to_dict()
            if pool[qid] and pool[qid] <= grades.keys():
                result = metrics(
                    rankings[qid, row["method"], row["cleaner"]],
                    {a: grades[a] for a in pool[qid]},
                )
                if result:
                    values.append(result)
        row["labelled_queries"] = len(values)
        for key in ("ndcg10", "pooled_recall10", "mrr10"):
            row[key] = (
                round(float(np.mean([x[key] for x in values])), 5)
                if values
                else "pending"
            )
    raw = pd.DataFrame(samples)
    raw.to_csv(OUT / "measurements.csv", index=False)
    summary = (
        raw.groupby(["method", "cleaner", "kind"])
        .agg(
            count=("ms", "size"),
            p50_ms=("ms", "median"),
            p95_ms=("ms", lambda s: s.quantile(0.95)),
            violations=("violations", "sum"),
            empty=("empty", "sum"),
        )
        .reset_index()
    )
    summary.to_csv(OUT / "by_type.csv", index=False)
    df = pd.DataFrame(records)
    df.to_csv(OUT / "benchmark.csv", index=False)
    (OUT / "benchmark.json").write_text(
        json.dumps(
            dict(
                metadata=metadata, results=records, by_type=summary.to_dict("records")
            ),
            indent=2,
        )
    )
    table = [" | ".join(df.columns), " | ".join(["---"] * len(df.columns))]
    table.extend(" | ".join(map(str, row)) for row in df.values)
    (OUT / "benchmark.md").write_text(
        "# Warm local retrieval, top 10\n\n" + "\n".join(table) + "\n"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--repeats", type=int, default=3)
    cli.add_argument("--warmups", type=int, default=2)
    cli.add_argument("--seed", type=int, default=42)
    run(**vars(cli.parse_args()))
