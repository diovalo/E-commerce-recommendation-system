# ShopSense status
Read PROJECT_SPEC.md and PROGRESS.md on every resume. Preserve local changes and .env. No commit, push, merge or deployment without approval.

## Baseline audit on main
- [x] Existing product recommendations, Groq authentication, offline title search, historical notice, bounded four-turn loop, tool names, 429 handling, existing tests, secret exclusion.
- [ ] Partial — product cards, citations, price/rating filtering, comparison, validation, grounding, multilingual handling, traces, dashboard, tests, README and setup.
- [ ] Missing — all five free-text rankers, full metadata index, resume, cleaners, advanced filters, all phase 3 evaluation files and metrics, structured extraction, agent evaluations, details and statistics, MCP, new dashboard views, package, API, containers, CI, logging, guides and final verification.
- [x] Captured full spec. Branch codex/shopsense created from main with existing changes preserved. Base pip check clean.
- [x] Docker Desktop Linux engine initially stopped. Started and verified locally.

## Current checklist

- [x] Phase 1. Isolated Python 3.13 environment installed. Dependency checks passed.
- [x] Phase 2 code. Five rankers, three cleaner variants, raw multilingual E5, all 12 columns, ASIN deduplication, upsert checkpoints, eligibility masks and original product recommendations.
- [x] Phase 2 verification. Reopened Chroma, checked 48,347 normalized 384-dimensional vectors, sampled metadata and alignment, tested five filtered rankers and German E5 search.
- [x] Phase 3 code. 40 development and 10 held-out cases, labels UI, deduplicated pool generator, timing, storage, quality metrics and CSV, JSON, Markdown reports.
- [x] Phase 3 automatic results. See eval/results/benchmark.md, benchmark.json and benchmark.csv. 550 timed searches across 11 configurations and two splits. No metadata violations.
- [ ] Phase 3 human review. The dashboard shows 1,673 pooled pairs. No human labels supplied. NDCG, pooled recall and MRR remain pending.
- [x] Phase 4. Pydantic schemas, grounded facts and ASIN links, historical disclaimer, bounded loop, reduced fields, trace and failure handling. Live Groq returned 10 rows satisfying price and rating. Five offline agent contract checks passed.
- [x] Phase 5. All five tools invoked by official MCP client over stdio. Configuration in docs/architecture.md.
- [x] Phase 6. Seven dashboard tabs. Browser search verified product cards and source identifiers on port 8517.
- [x] Phase 7. Package, six FastAPI routes, local integration tests, structured timing logs, CI definition, Dockerfiles and Compose configuration. Initial suite 23 passed. No remote CI run.
- [x] Docker Compose configuration validated, both local images built. Isolated API and MCP container tests 2 passed. UI container tests 6 passed. No services deployed.
- [x] Phase 8 guides, architecture and troubleshooting, evaluation methodology and 42 interview answers.
- [x] Live two-turn Groq check passed on a historical price and rating request followed by comparison. Zero filter violations, correct source URLs, no free shipping claim. See eval/results/live_agent.json.
- [x] Final local pytest suite 30 passed in 52.40 seconds. One upstream Starlette TestClient deprecation warning. Verified dashboard evaluation and labelling views in browser. Git ignores .env. No key matches found in versionable files. No commit, push, merge or deployment.
- [x] Reviewed PROJECT_SPEC.md against current implementation. CI awaits an authorized push. Docker smoke tests used isolated images without a running Compose stack. Benchmark results are local measurements and do not establish relevance.

## Independent review verification

The checklist below supersedes the original counts above for the review release. The original reports and judgments were compared with the source review ZIP. All eight files match byte for byte.

- [x] 1 Fixed. Reproduced both three-row selection leaks. Selections now preserve only validated, deduplicated IDs. The six required scenarios and malformed output cases pass.
- [x] 2 Fixed. Structured untrusted titles, verified field/value explanations in English and German, deterministic citations and an explicit empty response. The live two-turn check recovered from a Groq tool serialization error with a bounded JSON-only retry. A transient 429 cleared on a later check. See eval/development/live_agent.json.
- [x] 3 Fixed. Persistent Chroma storage and exact NumPy runtime retrieval documented. No new ANN engine or measurements.
- [x] 4 Fixed. Four inclusive flags with boundary tests. Independent scalar constraint checks found zero violations across 1,518 timed requests.
- [x] 5 Implemented. Six semantic no-match requests and an optional calibrated gate for dense and hybrid. Uncalibrated dense and hybrid returned results on all negative probes. The opt-in experiment used 12 exact title positives and 6 impossible intents.
- [ ] 5 Production calibration pending. The small probes do not justify a deployed threshold. Representative labelled calibration and separate validation are still required.
- [x] 6 Fixed. Two warmups, three shuffled passes, seed 42, 46 development inputs, 11 configurations, per-type reports and environment metadata in eval/development. No held-out query IDs in the new measurements. The new pool has 1,589 pairs. No human grades added.
- [x] 7 Fixed. Synthetic offline core ran in a clean Python 3.13 container without network, secrets, datasets, model binaries or E5. 50 passed. Full local suite including the real E5 index passed 57 in 61.98 seconds. One upstream TestClient deprecation warning. Remote CI has not run.
- [x] 8 Fixed within scope. Public label UI and writer disabled. Docker excludes judgments. Rolling shared search and Groq budgets fail closed. No per-user authentication or internet exposure.
- [x] 9 Verified. Temporary Compose stack passed UI health and API health, strict filters, comparison, recommendations, statistics and multilingual hybrid search. Streamlit AppTest inside the public UI container found 10 results, 5 charts and no label tab or labels file. Containers and network stopped and removed. No commit, push, merge or deployment.
