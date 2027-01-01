<div align="center">

<img src="assets/readme-hero.png" alt="ShopSense AI — Product search and recommendations in English and German" width="100%">

<h3>Find products, compare listings and see how five search methods rank them.</h3>

![Python](https://img.shields.io/badge/Python-43338a?style=flat)
![BM25](https://img.shields.io/badge/BM25-43338a?style=flat)
![E5](https://img.shields.io/badge/E5-43338a?style=flat)
![FastAPI](https://img.shields.io/badge/FastAPI-43338a?style=flat)
![Streamlit](https://img.shields.io/badge/Streamlit-43338a?style=flat)
![Groq](https://img.shields.io/badge/Groq-43338a?style=flat)
<br>
![5 methods](https://img.shields.io/badge/5%20methods-087568?style=flat)
![15 graded queries](https://img.shields.io/badge/15%20graded%20queries-087568?style=flat)
![2 languages](https://img.shields.io/badge/2%20languages-087568?style=flat)

**[Full local setup](#full-local-setup)** ·
**[Demo](#demo)** ·
**[Search quality](#search-quality)** ·
**[Design decisions](#design-decisions)** ·
**[Development commands](#development-commands)**

</div>

---

Search 48,347 Amazon listings from 2023 by keyword, budget and star rating. Compare two to four products or find similar items with TF-IDF and Word2Vec. Prices and availability reflect the historical sample.

<a id="full-local-setup"></a>

## 🚀 Full local setup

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

<a id="demo"></a>

## 🎬 Demo

The demo uses the full local setup. The lightweight local installation supports BM25 and precomputed recommendations. German dense search requires a local E5 index, and the assistant requires a configured Groq key.

[Watch the 55-second demo](docs/assets/demo/shopsense-demo.mp4) · [Regenerate the media](docs/assets/README.md)

![ShopSense search, chat and comparison](docs/assets/demo/shopsense-preview.gif)

<table>
<tr>
<td width="50%" valign="top"><a href="docs/assets/screenshots/01-smart-search.png"><img src="docs/assets/screenshots/01-smart-search.png" alt="Filter the catalog" width="100%"></a><br><b>Filter the catalog</b></td>
<td width="50%" valign="top"><a href="docs/assets/screenshots/02-shopping-assistant.png"><img src="docs/assets/screenshots/02-shopping-assistant.png" alt="Ask the assistant" width="100%"></a><br><b>Ask the assistant</b></td>
</tr>
<tr>
<td width="50%" valign="top"><a href="docs/assets/screenshots/03-product-comparison.png"><img src="docs/assets/screenshots/03-product-comparison.png" alt="Compare products" width="100%"></a><br><b>Compare products</b></td>
<td width="50%" valign="top"><a href="docs/assets/screenshots/04-evaluation-dashboard.png"><img src="docs/assets/screenshots/04-evaluation-dashboard.png" alt="Inspect retrieval scores" width="100%"></a><br><b>Inspect retrieval scores</b></td>
</tr>
</table>

[Evaluation dashboard](docs/assets/screenshots/04-evaluation-dashboard.png) · [Architecture](docs/assets/screenshots/05-architecture.png) · [German search](docs/assets/screenshots/06-german-search.png) · [Tool calls](docs/assets/screenshots/07-tool-calling.png)

<a id="search-quality"></a>

## 📊 Search quality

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

<a id="design-decisions"></a>

## 🏗️ Design decisions

- **Enforce filters before selecting results.** A listing outside the requested budget or rating range cannot displace an eligible match, even if its title closely matches the query.
- **Separate storage from ranking.** ChromaDB stores embeddings and metadata. Exact search over a memory-mapped NumPy export gives a reproducible ranking for this catalog size.
- **Build citations from product records.** The language model can select tools, while local code supplies product identifiers and prices from the retrieved listings.

<details>
<summary><b>System architecture</b></summary>

![ShopSense architecture](docs/assets/screenshots/05-architecture.png)

</details>

<a id="development-commands"></a>

## 🛠️ Development commands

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

<a id="reading-guide"></a>

## 📚 Reading guide

- [Implementation walkthrough](IMPLEMENTATION_GUIDE.md)
- [Architecture and MCP configuration](docs/architecture.md)
- [Evaluation protocol](docs/evaluation.md) and [runtime details](docs/runtime.md)
- [Original notebook and legacy recommender](docs/legacy.md)
- [Troubleshooting](docs/troubleshooting.md)

<a id="public-inference-limits"></a>

## 🧭 Public inference limits

SHOPSENSE_GROQ_RPM and SHOPSENSE_GROQ_DAILY default to 12 requests per rolling minute and 200 per rolling day. SHOPSENSE_SEARCH_RPM and SHOPSENSE_SEARCH_DAILY default to 60 and 2500. The limits are shared across users. For one-host multi-process use, set SHOPSENSE_QUOTA_DB to a shared writable SQLite path. Compose supplies the same database to both services. Storage failure denies inference. Keep external authentication and per-user access controls in front of any internet-facing service. The included configuration binds only to loopback.
