The current implementation is a useful first release.
However, the original project specification was lost
from your conversation context.

Continue building ShopSense AI autonomously.

DO NOT discard or unnecessarily rewrite the working
implementation. Inspect shopsense.py, app.py and the
existing tests first. Reuse everything that works.

IMPORTANT: Create a persistent PROJECT_SPEC.md containing
the complete requirements below, and a PROGRESS.md
checklist tracking implementation status.

Read both files whenever resuming this project so that
the specification survives conversation compaction.

Do not switch into mentoring mode.
Implement, execute, test, debug and verify the project
yourself. Continue through all milestones without
waiting for routine decisions.

Do not commit, push, merge or deploy without approval.
Preserve existing .env and never expose its contents.

PHASE 1 — AUDIT

Inspect the existing implementation and classify every
requirement below as completed, partial or missing.

Verify the current Git branch and preserve existing
uncommitted changes.

Use a dedicated feature branch for further development
if one is not already active.

Check Python dependency compatibility and use an isolated
virtual environment for additional ML dependencies.

PHASE 2 — MODERN INFORMATION RETRIEVAL

Implement the following retrieval methods through a
shared search interface:

1. Free-text TF-IDF
2. Free-text Word2Vec
3. BM25 using rank-bm25
4. Dense semantic retrieval using
   intfloat/multilingual-e5-small
5. Hybrid BM25 + dense retrieval using Reciprocal
   Rank Fusion

The existing product-to-product recommendations must
remain functional.

Use Sentence Transformers and persistent ChromaDB.

Use correct E5 query and passage prefixes.

Index the existing sample_products.csv containing
48,347 records, subject to documented validation and
deduplication.

Preserve all twelve metadata columns.

Batch embedding generation, persist the index and
support resumable indexing.

Use metadata filtering before top-k selection.
Support price, rating, reviews, category and bestseller.

Implement preprocessing experiments:
- Original cleaner
- Digit-preserving cleaner
- Digit and unit-preserving cleaner

Support English and German queries.

Do not silently substitute keyword search for semantic
search when the embedding model is unavailable.

PHASE 3 — EVALUATION

Create:

eval/queries.jsonl
eval/heldout_queries.jsonl
eval/judgments.csv
eval/metrics.py
eval/run_eval.py
eval/results/

Create 40 development queries covering:
- Exact products
- Semantic queries
- German queries
- Model numbers and capacities
- Multi-constraint queries
- Misspellings
- No-result queries

Create 10 additional held-out queries.

Implement result pooling, deduplication and a Streamlit
interface for manual relevance judgements.

Implement:
- NDCG@10
- Pooled Recall@10
- MRR@10
- P50 latency
- P95 latency
- Index build time
- Index storage measurement

Benchmark all methods under equivalent conditions.

Run the automatic latency and storage benchmarks.

Never invent relevance judgments or benchmark results.
Clearly mark metrics requiring human labels as pending.

Generate reproducible evaluation reports in CSV,
JSON and Markdown.

PHASE 4 — RAG AND AGENT IMPROVEMENTS

Retain the existing working Groq integration and model
unless compatibility requires a change.

Implement or verify:

- Pydantic structured query extraction
- Strict input validation
- Grounded generation from retrieved products
- Verifiable product citations using ASIN and URL
- Historical 2023 price and rating disclaimer
- Unsupported information handling
- Bounded tool-calling agent loop
- Maximum six agent steps
- Tool-call traces
- Graceful API rate-limit handling
- Offline retrieval without Groq
- Protection against untrusted product title instructions

Avoid unnecessary LLM calls.
Reuse deterministic Python functions for filtering,
calculations, rankings and statistics.

Implement separate evaluation for:
- Constraint extraction
- Filter violations
- Citation correctness
- Unsupported claims
- Multi-turn tool execution

PHASE 5 — CUSTOM MCP SERVER

Use the official MCP Python SDK.

Expose the same underlying functions used by the
shopping assistant:

search_products
get_product_details
compare_products
find_similar_products
get_category_statistics

Use stdio transport.

Test the actual MCP protocol using an integration client.

Provide configuration instructions and example requests.

PHASE 6 — PROFESSIONAL DASHBOARD

Improve the existing Streamlit interface with:

- Smart Search
- AI Shopping Assistant
- Product Comparison
- Similar Products
- Evaluation Dashboard
- Relevance Labelling
- How It Works

Include:
- Product images, prices, ratings and links
- Search method selector
- Metadata filters
- Interactive Plotly charts
- Retrieval performance comparisons
- Expandable source citations
- Tool-call traces
- Loading indicators and error states
- Responsive, consistent professional design

Verify the interface in a browser if available.

PHASE 7 — SOFTWARE ENGINEERING

Refactor incrementally into maintainable modules under
src/shopsense/ where appropriate.

Implement:
- FastAPI backend
- /health
- /search
- /ask
- /compare
- /recommend
- /statistics
- Dockerfiles
- Docker Compose
- GitHub Actions CI
- Structured logging
- pytest unit and integration tests

Keep the existing lightweight application functional
where feasible.

Run all available tests and fix failures.

Use small deterministic test fixtures for CI.
Do not require a live Groq key for routine automated tests.

PHASE 8 — DOCUMENTATION

Create comprehensive:

README.md
PROJECT_SPEC.md
PROGRESS.md
IMPLEMENTATION_GUIDE.md
INTERVIEW_PREPARATION.md
docs/architecture.md
docs/evaluation.md
docs/troubleshooting.md

Include Mermaid architecture diagrams.

The implementation guide must teach me the completed
codebase afterwards, including algorithms, mathematics,
data flow, architecture and technical decisions.

The interview guide must include at least 40 detailed
questions and answers based on the actual implementation.

FINAL VERIFICATION

Before declaring completion:

1. Verify all five retrieval methods.
2. Verify the persistent vector index.
3. Verify metadata filtering.
4. Verify the existing recommendation system.
5. Verify Groq integration with minimal live calls.
6. Verify multi-turn tool execution.
7. Verify the MCP server through an actual MCP client.
8. Verify FastAPI endpoints.
9. Run the entire test suite.
10. Verify Docker if available.
11. Launch and inspect the dashboard.
12. Verify no secrets are tracked by Git.
13. Run all benchmarks possible without manual labels.
14. Review PROJECT_SPEC.md against the implementation.

If something is blocked by external dependencies, rate
limits, unavailable software or human relevance labels,
record the exact blocker and continue all independent work.

Do not declare the entire project complete while required
features are missing.

At the end, provide a requirements completion matrix,
actual test results, benchmark results, file changes,
launch instructions and remaining limitations.

Start implementing immediately after the initial audit.
Do not stop after creating the plan.
## Independent review acceptance criteria

Preserve existing code and original reports. Keep candidates separate from selected ASINs. Test one of three, two of ten, empty, unknown, duplicate and overlapping tool results. Only validated IDs may reach the final answer. Accept structured optional English and German evidence, keep untrusted titles separate, validate numeric claims and render facts and links deterministically.

Document persistent Chroma storage and exact NumPy runtime search. Native Chroma retrieval remains optional. Support inclusive and exclusive price and star bounds and independently verify constraints. Evaluate semantic no-match intents without impossible filters. Require evidence for any abstention cutoff.

Use repeated warmed, shuffled development measurements with machine and dependency metadata and per-type reports. Keep held-out relevance isolated and human metrics pending without judgments. Separate synthetic offline tests from artifact integration. Verify workflow dependencies in a clean environment.

Disable public label changes, protect evaluation data and implement server-side inference quotas. Test all fixes, run available tests, exercise Compose locally, inspect the dashboard, update documentation and report outstanding limitations. No commits, pushes, merges or deployments without approval.
