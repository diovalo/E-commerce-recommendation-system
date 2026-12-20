# Evaluation protocol

Run `python -m eval.run_eval` from the repository root after indexing. Keep the same machine, power mode and library versions across paired runs. Set PYTHONHASHSEED=0 before starting Python for repeatable Word2Vec initialization. Run the agent contract separately with `python -m eval.agent`.

## Retrieval

The new runner writes only to eval/development. The original eval/results directory remains a frozen historical record. The current run uses 40 development queries and six impossible intents with no metadata filters. It never loads the 10 held-out queries. Use python -m eval.run_eval --warmups 2 --repeats 3 --seed 42. Every configuration receives the same seeded sequence of independently shuffled passes. Warmups precede measurement. Each row in measurements.csv records one request. by_type.csv groups latency, violations and empty responses by configuration and query class. The scalar eval.constraints oracle checks result records independently of the vectorized retrieval mask. benchmark.json includes machine and package details. Methods run sequentially, so machine load can affect comparisons.

The original 40 development cases and 10 held-out cases include keyword, semantic, German, capacity, constrained, typo and empty-set requests. Reserve held-out results for final checks. Do not tune against them. The historical baseline used one warmup per split and one pass. Timings use perf_counter and include filtering, encoding, ranking and row materialization. They exclude UI, API network and model initialization. P50 and P95 summarize measured requests, so a ten-query tail is noisy. Validation of returned IDs happens outside the timer.

Lexical indexes and Word2Vec include preprocessing in build time. Storage uses protocol 5 pickle size on disk. Never unpickle untrusted files. E5 cost includes recorded batch indexing time and export. Its storage includes Chroma files and the NumPy copy, excluding model download. Hybrid sums its two components. Shared storage should only be counted once in a deployment. Cleaning variants apply to the lexical and Word2Vec experiments. E5 always uses raw text.

## Human assessment

The pool unions top-ten ASINs across methods and variants for each query. Lexicographic IDs hide retrieval order. In Relevance Labelling, check the exact intent and constraints. Use 0 for wrong or contradictory, 1 for partial matches, 2 for a strong match. Leave uncertain items unlabelled. Use a single writer. Rerun evaluation after saving. Only fully covered pools with a positive grade enter macro means. Empty or all-negative pools have undefined recall and are excluded. Report labelled query counts alongside scores. Pooled recall cannot estimate unobserved products outside the pool.

NDCG divides discounted gains (2^grade − 1)/log2(rank + 1) by the ideal ordering. Recall divides retrieved positives by pooled positives. MRR averages reciprocal first-positive rank with zero for misses. Every measure truncates at ten.

## Agent

The offline script isolates schema parsing, constraint compliance, URL checks, unsupported text suppression and two-turn tool dispatch with scripted replies. It measures the application contract. It cannot establish model extraction accuracy on unseen language. Live checks incur API usage. Filter violations in retrieval reports count returned ASINs outside the eligible set.

The opt-in command `python -m eval.live_agent` tests one real two-turn exchange and writes eval/development/live_agent.json. The first turn requests headphones with a price ceiling and minimum rating. The follow-up requests a comparison and asks about free shipping. The script checks returned tool arguments, filter compliance, agreement with stored product URLs, rejection of a shipping promise and identifier continuity. This single example is a smoke test, not a population accuracy estimate.

## Experimental abstention

Run python -m eval.calibrate with the local E5 index. It fits separate dense and hybrid top-result cosine thresholds by maximizing training balanced accuracy over 12 seeded exact-title probes and six impossible intents. Those probes test the mechanics. They are neither human relevance labels nor a representative estimate of semantic accuracy. The report in eval/development/probe_calibration.json identifies the index revision and cleaner. For a local experiment set SHOPSENSE_CALIBRATION to its path. Clear the variable for the uncalibrated baseline. A mismatched index or cleaner fails explicitly. Do not set the probe threshold in production. Collect representative human-verified positive and negative requests and validate on a separate sample first.

The 46 development inputs include six semantic no-match probes. With abstention disabled, dense and hybrid return neighbors even for those requests. Review empty counts in by_type.csv separately from hard constraint failures. The new benchmark includes zero-order artifact costs recorded at initial build for E5 and freshly measured lexical build times. Hybrid storage and time sum its two components.
