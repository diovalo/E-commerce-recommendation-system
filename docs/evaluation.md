# Evaluation protocol

Run `python -m eval.run_eval` from the repository root after indexing. Keep the same machine, power mode and library versions across paired runs. Set PYTHONHASHSEED=0 before starting Python for repeatable Word2Vec initialization. Run the agent contract separately with `python -m eval.agent`.

## Retrieval

The new runner writes only to eval/development. The original eval/results directory remains a frozen historical record. The current run uses 40 development queries and six impossible intents with no metadata filters. It never loads the 10 held-out queries. Use python -m eval.run_eval --warmups 2 --repeats 3 --seed 42. Every configuration receives the same seeded sequence of independently shuffled passes. Warmups precede measurement. Each row in measurements.csv records one request. by_type.csv groups latency, violations and empty responses by configuration and query class. The scalar eval.constraints oracle checks result records independently of the vectorized retrieval mask. benchmark.json includes machine and package details. Methods run sequentially, so machine load can affect comparisons.

The original 40 development cases and 10 held-out cases include keyword, semantic, German, capacity, constrained, typo and empty-set requests. Reserve held-out results for final checks. Do not tune against them. The historical baseline used one warmup per split and one pass. Timings use perf_counter and include filtering, encoding, ranking and row materialization. They exclude UI, API network and model initialization. P50 and P95 summarize measured requests, so a ten-query tail is noisy. Validation of returned IDs happens outside the timer.

Lexical indexes and Word2Vec include preprocessing in build time. Storage uses protocol 5 pickle size on disk. Never unpickle untrusted files. E5 cost includes recorded batch indexing time and export. Its storage includes Chroma files and the NumPy copy, excluding model download. Hybrid sums its two components. Shared storage should only be counted once in a deployment. Cleaning variants apply to the lexical and Word2Vec experiments. E5 always uses raw text.

## AI-assisted development assessment

The published grades in [judgments.csv](../eval/judgments.csv) were assigned by an AI assistant using listing titles and catalog attributes. No independent human review was performed. The 15 queries were selected for intent coverage before scoring. The pool joins the top ten from each of 11 method and cleaner combinations, deduplicated by query and ASIN. Candidates were reviewed in ASIN order. The 477 pairs comprise 99 strong matches (2), 28 partial matches (1) and 350 misses (0). A second AI review changed 20 grades before rescoring the same rankings. A bundle that includes the requested item alongside a different primary product earns partial credit.

| Intent | Query IDs | Grading boundary |
| --- | --- | --- |
| Exact | d1, d4, d7 | Require the named product and explicit specifications. An unspecified brand or unconfirmed wheel shape can earn partial credit. A flat disc, wrong capacity, adapter or cable without both required connectors scores zero. |
| Semantic | d8, d11, d13 | Assess suitability for keeping drinks warm, blocking noise during sleep or removing fur from furniture. Insulated mugs and carafes earn full credit, insulated single-use cups earn partial credit and ordinary cups score zero. Adult sleep plugs earn full credit. Masking and general hearing protection earn partial credit. Infant-only products score zero. Grooming tools and floor-only robots miss the furniture request. |
| German | d15, d16, d17, d20 | Require wireless headphones, laptop bags, coffee machines or camera memory cards respectively. Laptop backpacks count. A model kit of an espresso machine scores zero. |
| Model or capacity | d21, d22 | Require a 512 GB microSD or case for the base iPhone 13. Other capacities and Pro-only cases do not qualify. |
| Filtered | d27, d32 | Check headphones against price and stars, cables against price and review count. All 46 candidates met their metadata filters. Accessories can still miss the requested product. |
| Typo | d35 | Interpret *wirless mouse* as wireless mouse. Require evidence of wireless operation. Keyboard bundles that include one earn partial credit. |

The default results use the units cleaner. Scores are macro means, so a large pool has the same weight as a small one. Precision divides the count of grades 1 or 2 by ten, counting unfilled slots as misses. MRR uses the reciprocal rank of the first such product, or zero. The README uses `mrr10_all` and `precision10` over all 15 graded queries. For d15 no listing establishes the required wireless headphone capability. Its ideal gain and positive count are zero. The original `ndcg10`, `pooled_recall10` and `mrr10` columns retain the project's positive-pool convention (14 queries). nDCG discounts gain (2^grade − 1) by log2(rank + 1). Recall covers only known positives in the pool. Missing positives elsewhere in the catalog cannot be measured here.

Run `python -m eval.rescore` to reproduce the [aggregate](../eval/development/benchmark.md) and [per-query](../eval/development/quality_by_query.csv) reports from the saved rankings. This preserves the existing latency measurements over 46 cases. The report includes the six impossible intents for timing only. A changed candidate pool requires fresh review. Treat small differences cautiously given the purposive sample, title-only evidence for some products and possible AI grading bias.

## Independent human review

In research mode the lab saves human grades separately in the ignored `.local/human_judgments.csv`. Use a single writer. Assign 0 for wrong, 1 for partial and 2 for a strong match. Leave uncertain pairs open. Run `python -m eval.run_eval --human` to generate local reports using only fully covered human pools. This replaces local development reports. Do not mix the two sources or publish human scores without checking coverage and consent.

## Agent

The offline script isolates schema parsing, constraint compliance, URL checks, unsupported text suppression and two-turn tool dispatch with scripted replies. It measures the application contract. It cannot establish model extraction accuracy on unseen language. Live checks incur API usage. Filter violations in retrieval reports count returned ASINs outside the eligible set.

The opt-in command `python -m eval.live_agent` tests one real two-turn exchange and writes eval/development/live_agent.json. The first turn requests headphones with a price ceiling and minimum rating. The follow-up requests a comparison and asks about free shipping. The script checks returned tool arguments, filter compliance, agreement with stored product URLs, rejection of a shipping promise and identifier continuity. This single example is a smoke test, not a population accuracy estimate.

## Experimental abstention

Run python -m eval.calibrate with the local E5 index. It fits separate dense and hybrid top-result cosine thresholds by maximizing training balanced accuracy over 12 seeded exact-title probes and six impossible intents. Those probes test the mechanics. They are neither human relevance labels nor a representative estimate of semantic accuracy. The report in eval/development/probe_calibration.json identifies the index revision and cleaner. For a local experiment set SHOPSENSE_CALIBRATION to its path. Clear the variable for the uncalibrated baseline. A mismatched index or cleaner fails explicitly. Do not set the probe threshold in production. Collect representative human-verified positive and negative requests and validate on a separate sample first.

The 46 development inputs include six semantic no-match probes. With abstention disabled, dense and hybrid return neighbors even for those requests. Review empty counts in by_type.csv separately from hard constraint failures. The new benchmark includes zero-order artifact costs recorded at initial build for E5 and freshly measured lexical build times. Hybrid storage and time sum its two components.
