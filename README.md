# ShopSense AI

ShopSense searches 48,347 historical Amazon listings in English and German.
The dashboard combines a Groq shopping assistant with local retrieval and a human evaluation lab.
Search by keywords, budget and star rating, compare two to four ASINs, or ask for
similar products using TF-IDF or Word2Vec. All product data comes from the 2023
sample. Prices and availability may have changed.

## Demo

![ShopSense AI search, assistant and comparison preview](docs/assets/demo/shopsense-preview.gif)

[Watch the 55-second demo](docs/assets/demo/shopsense-demo.mp4) · [Regenerate the media](docs/assets/README.md)

| Search | Assistant | Comparison |
| --- | --- | --- |
| [![Smart search](docs/assets/screenshots/01-smart-search.png)](docs/assets/screenshots/01-smart-search.png) | [![Shopping assistant](docs/assets/screenshots/02-shopping-assistant.png)](docs/assets/screenshots/02-shopping-assistant.png) | [![Product comparison](docs/assets/screenshots/03-product-comparison.png)](docs/assets/screenshots/03-product-comparison.png) |

[Evaluation dashboard](docs/assets/screenshots/04-evaluation-dashboard.png) · [Architecture](docs/assets/screenshots/05-architecture.png) · [German search](docs/assets/screenshots/06-german-search.png) · [Tool calls](docs/assets/screenshots/07-tool-calling.png)

The demo uses the full local setup. The lightweight Streamlit deployment supports BM25 and precomputed recommendations. German dense search requires a local E5 index, and the assistant requires a configured Groq key.

## Design decisions

- **Enforce filters before selecting results.** A listing outside the requested budget or rating range cannot displace an eligible match, even if its title closely matches the query.
- **Separate storage from ranking.** ChromaDB stores embeddings and metadata. Exact search over a memory-mapped NumPy export gives a reproducible ranking for this catalog size.
- **Build citations from product records.** The language model can select tools, while local code supplies product identifiers and prices from the retrieved listings.

## Release notes

ChromaDB persists the E5 embeddings and metadata. NumPy performs exact runtime retrieval over eligible vectors in a memory-mapped export. The reported dense and hybrid timings measure this path. No ANN performance claim is made.

Public mode is the default. It hides the labelling tab and guards the writer. Compose uses a read-only model cache and a shared quota volume. It excludes the research labels and historical results from images. To label data locally on a trusted machine, set both SHOPSENSE_MODE=research and SHOPSENSE_ALLOW_LABELS=1 before starting Streamlit on loopback. Never use these settings for public traffic.

POST /search accepts min_price, max_price, min_stars and max_stars. Each endpoint has a corresponding boolean with the suffix _inclusive, default true. For example, {"query":"headphones","max_price":50,"max_price_inclusive":false,"min_stars":4,"min_stars_inclusive":false} requires a price below 50 and a rating above 4. POST /ask accepts language (en or de) and explain (default false). Chat sends product titles as untrusted structured data. Final citations and numbers are always constructed locally.

Run the offline suite with python -m pytest -q --ignore=tests/test_index.py using requirements-ci.txt. Dockerfile.ci verifies the same dependencies without copying the dataset, models, .env or indexes. The default local pytest run additionally checks available E5 artifacts.

Use python -m eval.run_eval --warmups 2 --repeats 3 --seed 42 for [development results](eval/development/benchmark.md). The [original reports](eval/results/benchmark.md) remain separate. Quality metrics need human grades. See [evaluation](docs/evaluation.md) for the abstention experiment.

## Full local setup

From the repository root on Windows with Python 3.13, run

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-ml.txt
.venv\Scripts\python fetch_model.py
.venv\Scripts\python -m src.shopsense.index
.venv\Scripts\python -m streamlit run app.py
```

For chat, set GROQ_API_KEY in an ignored .env file or environment variable.
GROQ_MODEL is optional and defaults to openai/gpt-oss-120b. Keep real keys out
of .env.example. Chat sends the prompt, up to three prior exchanges with product
IDs and current tool results to Groq. Clear conversation resets session history.
Local search works without Groq. A lightweight installation using only
`requirements.txt` supports BM25, the precomputed recommendations and basic chat.
Choose the full setup for all five methods. On Windows, requirements-windows.lock
records the tested environment. Use the same interpreter for every command.

The sample and precomputed results are included. Keep them in sync when rebuilding.
Run the index command again to resume interrupted embedding batches. The ignored
.local directory contains weights, Chroma and generated matrices. Search uses
BM25 by default. Choose dense or hybrid for German. Changing the cleaner affects
lexical features and Word2Vec. Metadata controls apply before top-k selection.

## Development commands

```powershell
.venv\Scripts\python -m uvicorn api:app --host 127.0.0.1 --port 8000
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m eval.agent
$env:PYTHONHASHSEED="0"
$env:OPENBLAS_NUM_THREADS="1"
.venv\Scripts\python -m eval.run_eval
docker compose config --quiet
docker compose up --build
```

Run the server commands in separate terminals. The API exposes GET /health and
POST /search, /compare, /recommend, /statistics and /ask. See the interactive
schema at http://127.0.0.1:8000/docs. For example, POST
`{"query":"Kopfhörer","method":"hybrid","max_price":50,"min_stars":4}`
to /search. POST `{"prompt":"Find a coffee maker under $60"}` to /ask.
The API is stateless. The dashboard keeps conversation context within a session.
Docker Compose binds the dashboard to loopback port 8501 and the API to 8000.

## Reading guide

- [Implementation walkthrough](IMPLEMENTATION_GUIDE.md)
- [Architecture and MCP configuration](docs/architecture.md)
- [Evaluation protocol](docs/evaluation.md) and [measured local results](eval/results/benchmark.md)
- [Troubleshooting](docs/troubleshooting.md)

## Original notebook and legacy recommender

The figures below describe the earlier full-dataset experiment. They do not measure free-text search or Groq latency. The existing hosted link points to the earlier application.

Content-based product recommendations over **1.4M real Amazon listings** using TF-IDF and Word2Vec : both methods stay under 10 ms per query by restricting similarity search to the product's own category.

**[Live Dashboard →](https://e-commerce-recommendation-system-8zjl6qf4zau7hofwckwjaf.streamlit.app/)**

---

## Results

| Method | Median latency | P95 latency | Sub-100ms |
|--------|---------------|-------------|-----------|
| TF-IDF | **6.2 ms** | 14.7 ms | 100% |
| Word2Vec | **3.5 ms** | 10.9 ms | 100% |

Benchmarked on the full 1,426,337-product dataset — 50 trials × 5 randomly sampled products.

---

## How it works

Both recommenders are **category-aware**: instead of running cosine similarity across all 1.4M products, each query is scoped to the ~5,700-product slice that shares the queried item's category. This single optimisation is enough to hit sub-10 ms with exact cosine similarity — no approximate nearest-neighbour index needed.

**TF-IDF**
- 50K-feature bigram matrix over cleaned product titles (`sublinear_tf=True`)
- Query: `linear_kernel` on the sparse category submatrix only

**Word2Vec**
- 100-dimensional model (window=5, min_count=2, epochs=5) — 117,653-word vocabulary
- Each product = mean of its token vectors, L2-normalised
- Query: dot product on the normalised category submatrix (equivalent to cosine similarity)

---

## Project structure

```
.
├── recommendation_system.ipynb  # Full analysis notebook (all sections executed)
├── app.py                       # Streamlit dashboard (Search, Overview, Benchmark tabs)
├── precompute.py                # One-time script — trains models, writes artifacts to models/
├── create_sample.py             # Generates stratified 50K-product demo sample
├── shopsense.py                 # Catalog tools and Groq client
├── test_shopsense.py            # Offline tests
├── requirements.txt             # Dashboard dependencies
├── data/
│   ├── amazon_products.csv      # Full dataset — not tracked (see Dataset section)
│   ├── amazon_categories.csv    # Category ID → name mapping — not tracked
│   └── sample_products.csv      # Stratified 50K sample — tracked, used by app
└── models/                      # Pre-computed artifacts — tracked
    ├── products.csv             # Cleaned product subset
    ├── recs.csv.gz              # Pre-computed top-10 recs per product (both methods)
    ├── doc_vectors_norm.npy     # Normalised Word2Vec document vectors
    ├── w2v_vectors.kv           # Gensim KeyedVectors
    ├── category_index.json      # Category → row index mapping
    └── meta.json                # Vocab size, product count
```

---

## Dataset

[Amazon Products 2023](https://www.kaggle.com/datasets/asaniczka/amazon-products-dataset-2023-1-4m-products) — 1,426,337 products across 248 categories.

Download via kagglehub:

```python
import kagglehub
path = kagglehub.dataset_download("asaniczka/amazon-products-dataset-2023-1-4m-products")
```

Place `amazon_products.csv` and `amazon_categories.csv` in `data/` before running the notebook or `precompute.py`.

---

## Getting started

```bash
git clone https://github.com/diovalo/E-commerce-recommendation-system.git
cd E-commerce-recommendation-system
pip install pandas numpy scikit-learn gensim scipy matplotlib seaborn jupyter
```

**Option A — run the notebook (full analysis):**
```bash
jupyter notebook recommendation_system.ipynb
# Full execution ~10–15 min (Word2Vec training dominates)
```

**Option B — optionally regenerate demo artifacts from the full dataset:**
```bash
python create_sample.py      # generate data/sample_products.csv (once)
python precompute.py         # train models, write models/ (once, ~10 min)
```

The Streamlit app loads from pre-computed artifacts in `models/` — no ML packages needed at runtime.

---

## Notebook sections

| # | Section | Description |
|---|---------|-------------|
| 1 | Setup & Data Loading | Imports, load + merge CSVs, print schema |
| 2 | Exploratory Data Analysis | Category distribution, title-length histogram |
| 3 | Text Preprocessing | `clean_text` function, apply to titles, drop short rows |
| 4 | TF-IDF Recommender | Build sparse matrix, category index, `get_tfidf_recommendations` |
| 5 | Word2Vec Recommender | Train model, build normalised doc-vector matrix, `get_w2v_recommendations` |
| 6 | Performance Benchmark | 50 × 5 timed trials — mean / median / P95 / sub-100ms % |
| 7 | Demo | Top-5 from each method across 3 categories |
| 8 | Summary | Dataset size, categories, and latency in one block |

---

## Design decisions

- **No ANN index (FAISS/HNSW):** Category scoping cuts the search space by ~248×, making exact cosine similarity fast enough without extra infrastructure.
- **`linear_kernel` over `cosine_similarity`:** Skips a redundant normalisation pass on already unit-norm sparse vectors.
- **`sublinear_tf=True`:** Dampens keyword repetition in product titles (e.g. "wireless wireless headphones").
- **Pre-normalised Word2Vec matrix:** Dot product of two unit-norm vectors equals cosine similarity — no division at query time.
- **Pre-computed artifacts** let the dashboard serve recommendations without training models at startup.

## Public inference limits

SHOPSENSE_GROQ_RPM and SHOPSENSE_GROQ_DAILY default to 12 requests per rolling minute and 200 per rolling day. SHOPSENSE_SEARCH_RPM and SHOPSENSE_SEARCH_DAILY default to 60 and 2500. The limits are shared across users. For one-host multi-process use, set SHOPSENSE_QUOTA_DB to a shared writable SQLite path. Compose supplies the same database to both services. Storage failure denies inference. Keep external authentication and per-user access controls in front of any internet-facing service. The included configuration binds only to loopback.
