# ShopSense AI

ShopSense searches 48,347 historical Amazon listings in English and German.
The dashboard combines a Groq shopping assistant with local retrieval and a retrieval evaluation dashboard.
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

The demo uses the full local setup. The lightweight local installation supports BM25 and precomputed recommendations. German dense search requires a local E5 index, and the assistant requires a configured Groq key.

## Search quality

**AI-assisted evaluation of 15 of 40 development queries**, including four in German. An AI assistant graded all 477 query–product pairs in the selected pools from the catalog listings. No human reviewer validated these grades. The sample is exploratory and the ten held-out queries were excluded.

| Search method | Precision@10 | MRR@10 | nDCG@10 | Pooled recall@10 |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 0.280 | 0.528 | 0.408 | 0.319 |
| Word2Vec | 0.247 | 0.309 | 0.264 | 0.199 |
| BM25 | 0.300 | 0.594 | 0.471 | 0.419 |
| Dense E5 | 0.487 | 0.611 | 0.685 | 0.761 |
| Hybrid | 0.447 | 0.728 | 0.753 | 0.688 |

Hybrid scored 0.753 on nDCG@10, ahead of BM25 at 0.471. The sample is too small to establish a reliable advantage over dense E5. E5 retrieved the largest share of known relevant products.

On the three German queries with relevant candidates, E5 scored 0.711 on nDCG@10, hybrid 0.538 and BM25 0.106. This early result suggests multilingual embeddings help match German requests to English listings. For *kabellose Kopfhörer* (wireless headphones), none of the pooled listings established a wireless headphone match. Precision and MRR count that miss across all 15 queries. nDCG and pooled recall use the 14 queries with at least one relevant candidate.

These scores use the default cleaning configuration and saved rankings. [Grading protocol](docs/evaluation.md) · [Per-query results](eval/development/quality_by_query.csv) · [All configurations](eval/development/benchmark.md)

## Design decisions

- **Enforce filters before selecting results.** A listing outside the requested budget or rating range cannot displace an eligible match, even if its title closely matches the query.
- **Separate storage from ranking.** ChromaDB stores embeddings and metadata. Exact search over a memory-mapped NumPy export gives a reproducible ranking for this catalog size.
- **Build citations from product records.** The language model can select tools, while local code supplies product identifiers and prices from the retrieved listings.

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
.venv\Scripts\python -m eval.rescore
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
- [Evaluation protocol](docs/evaluation.md) and [runtime details](docs/runtime.md)
- [Original notebook and legacy recommender](docs/legacy.md)
- [Troubleshooting](docs/troubleshooting.md)

## Public inference limits

SHOPSENSE_GROQ_RPM and SHOPSENSE_GROQ_DAILY default to 12 requests per rolling minute and 200 per rolling day. SHOPSENSE_SEARCH_RPM and SHOPSENSE_SEARCH_DAILY default to 60 and 2500. The limits are shared across users. For one-host multi-process use, set SHOPSENSE_QUOTA_DB to a shared writable SQLite path. Compose supplies the same database to both services. Storage failure denies inference. Keep external authentication and per-user access controls in front of any internet-facing service. The included configuration binds only to loopback.
