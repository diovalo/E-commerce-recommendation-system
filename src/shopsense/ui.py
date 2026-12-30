from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from eval.rescore import HUMAN
from eval.run_eval import queries

from .safety import research
from .search import CLEANERS, METHODS, engine, search_products
from .service import citations, compare_products, find_similar_products


def cards(rows):
    if not rows:
        st.info("No matches. Try fewer constraints.")
    for row in rows:
        with st.container(border=True):
            image, info = st.columns([1, 5])
            if row["imgUrl"].startswith("https://"):
                image.image(row["imgUrl"], width=105)
            info.text(row["title"])
            price = f"${row['price']:.2f}" if row["price"] else "Price unknown"
            info.caption(
                f"{price}  ·  ★ {row['stars']}  ·  {row['reviews']:,} reviews  ·  {row['categoryName']}"
            )
            with info.expander("Source · " + row["asin"]):
                st.link_button("Amazon listing", citations([row])[0]["url"])
                st.caption("Amazon Products 2023 · Price and rating may have changed.")


def smart():
    st.subheader("Find a product")
    st.caption(
        "Use BM25 for model numbers, dense for German or descriptions, and hybrid for both. Prices are in USD."
    )
    with st.form("smart"):
        query = st.text_input(
            "Product or need", placeholder="Coffee maker · Kopfhörer · 512 GB micro SD"
        )
        a, b, c = st.columns(3)
        method = a.selectbox("Retrieval", METHODS, index=2)
        cleaner = b.selectbox("Lexical preprocessing", CLEANERS, index=2)
        category = c.selectbox(
            "Category",
            [None] + sorted(engine().df.categoryName.unique()),
            format_func=lambda x: x or "All categories",
        )
        a, b, c, d, e = st.columns(5)
        low = a.number_input("Min USD", min_value=0.0)
        high = b.number_input("Max USD", min_value=0.0, value=None)
        stars = c.slider("Min stars", 0.0, 5.0, 0.0, 0.1)
        reviews = d.number_input("Min reviews", min_value=0)
        best = e.checkbox("Bestsellers")
        with st.expander("Price and rating boundaries"):
            ceiling = st.slider("Max stars", 0.0, 5.0, 5.0, 0.1)
            exclusive = st.multiselect(
                "Exclude exact endpoints",
                ["min_price", "max_price", "min_stars", "max_stars"],
            )
        if st.form_submit_button("Search catalog", type="primary"):
            try:
                with st.spinner("Ranking eligible products…"):
                    st.session_state.results = search_products(
                        query=query,
                        method=method,
                        cleaner=cleaner,
                        category=category,
                        min_price=low,
                        max_price=high,
                        min_stars=stars,
                        max_stars=ceiling,
                        **{key + "_inclusive": False for key in exclusive},
                        min_reviews=reviews,
                        bestseller=True if best else None,
                    )
            except (ValueError, RuntimeError, ImportError, OSError) as exc:
                st.session_state.pop("results", None)
                st.error(str(exc))
    if "results" in st.session_state:
        cards(st.session_state.results)


def compare():
    st.subheader("Compare up to four products")
    options = [r["asin"] for r in st.session_state.get("results", [])]
    ids = st.multiselect(
        "Select results or enter ASINs",
        options,
        accept_new_options=True,
        max_selections=4,
    )
    if len(ids) >= 2:
        try:
            rows = compare_products(ids)
            if len(rows) != len(ids):
                st.warning("Some identifiers were not found.")
            if rows:
                st.plotly_chart(
                    px.bar(
                        pd.DataFrame(rows),
                        x="asin",
                        y="price",
                        color="stars",
                        title="Historical price in USD",
                    )
                )
            cards(rows)
        except ValueError:
            st.error("Use distinct ten-character ASINs.")


def similar():
    st.subheader("Explore alternatives in the same category")
    code = st.text_input("Product ASIN", max_chars=10)
    method = st.radio("Similarity", ["tfidf", "w2v"], horizontal=True)
    if code:
        try:
            cards(find_similar_products(code.upper(), method))
        except ValueError:
            st.warning("Enter a ten-character ASIN.")


def evaluation():
    st.subheader("Retrieval benchmarks")
    path = Path("eval/development/benchmark.csv")
    if not path.exists():
        st.info("Run python -m eval.run_eval to populate this view.")
        return
    results = pd.read_csv(path)
    split = st.radio("Query set", results.split.unique(), horizontal=True)
    frame = results[results.split == split]
    st.plotly_chart(
        px.bar(
            frame[frame.cleaner == "units"],
            x="method",
            y=["p50_ms", "p95_ms"],
            barmode="group",
            title="Warm retrieval latency (ms)",
        )
    )
    left, right = st.columns(2)
    left.plotly_chart(
        px.bar(
            frame,
            x="method",
            y="build_s",
            color="cleaner",
            barmode="group",
            title="Index build time (seconds)",
        )
    )
    right.plotly_chart(
        px.bar(
            frame.assign(MiB=frame.bytes / 2**20),
            x="method",
            y="MiB",
            color="cleaner",
            barmode="group",
            title="Index storage (MiB)",
        )
    )
    st.dataframe(frame, hide_index=True)
    st.caption(
        f"Label source: {frame.label_source.iloc[0]}. "
        f"Precision and mrr10_all use {frame.graded_queries.iloc[0]} graded queries. "
        f"Other quality scores use {frame.labelled_queries.iloc[0]} pools with positives."
    )


def label():
    if not research():
        return
    st.subheader("Review pooled candidates")
    pool = Path("eval/development/pool.csv")
    if not pool.exists():
        st.info("Build the retrieval pool before labelling.")
        return
    path = HUMAN
    path.parent.mkdir(exist_ok=True)
    labels = (
        pd.read_csv(path, dtype={"asin": str})
        if path.exists()
        else pd.DataFrame(columns=["qid", "asin", "grade"])
    )
    todo = (
        pd.read_csv(pool, dtype={"asin": str})
        .merge(labels, how="left")
        .dropna(subset=["asin"])
    )
    todo = todo[todo.grade.isna()]
    st.caption(f"{len(todo):,} remaining · Save only human judgments")
    if todo.empty:
        return
    cases = {q["qid"]: q for s in ("queries", "no_match") for q in queries(s)}
    qid = st.selectbox("Query ID", todo.qid.unique())
    st.json(cases[qid])
    asin = todo[todo.qid == qid].asin.iloc[0]
    df = engine().df
    cards(df[df.asin == asin].to_dict("records"))
    grade = st.radio(
        "Relevance",
        [0, 1, 2],
        index=None,
        key=qid + asin,
        format_func=lambda i: ["Irrelevant", "Partial", "Highly relevant"][i],
    )
    if st.button("Save judgment", disabled=grade is None):
        if not research():
            return
        labels.loc[len(labels)] = [qid, asin, grade]
        tmp = path.with_suffix(".tmp")
        labels.to_csv(tmp, index=False)
        tmp.replace(path)
        st.rerun()
