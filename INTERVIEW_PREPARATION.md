# ShopSense AI interview preparation

## 1. What problem does ShopSense solve?

It converts a free-text request or known ASIN into a small set of historical products. The user can specify hard constraints, compare factual fields and follow source links. Inventory, checkout and real-time pricing are outside the catalog.

## 2. Why preserve two catalog views?

The original recommendation files store integer offsets into a cleaned sample. Search needs all 48,347 rows. Applying the shorter frame's offsets to the larger one would silently corrupt identity after the first dropped row.

## 3. Why deduplicate on ASIN?

An ASIN identifies a listing in this dataset. Titles can repeat across variants, so title deduplication can erase valid options. The loader keeps the first row for a repeated identifier and validates fields before use.

## 4. How is legacy alignment checked?

The loader repeats lowercasing, ASCII punctuation and digit removal, whitespace normalization and the minimum cleaned length. It compares the resulting title and category columns in order with the tracked products file and refuses mismatches.

## 5. Why preserve all twelve columns?

Retrieval needs the title while eligibility needs rating, reviews, price, category and bestseller status. Keeping images, identifiers and links with the same row also lets views cite results without a second uncertain join.

## 6. How are missing or unknown prices treated?

A missing CSV field fails validation. A literal zero can indicate unavailable pricing. A maximum-budget request excludes those records and the assistant formats zero as unknown. Category medians ignore zero prices.

## 7. How do the cleaners differ?

The original erases model numbers. The digits variant keeps numbers but splits punctuation. The units variant joins common capacity and measurement tokens so a spaced capacity can match the compact form.

## 8. Why can aggressive normalization hurt?

Consider phones labelled 13 and 14. Removing the digits destroys a key distinction. Conversely, joining every number to the next word could merge unrelated tokens, so the units rule uses a constrained vocabulary.

## 9. What is the TF-IDF score?

Each feature weight combines 1 + ln(term frequency) with smoothed inverse document frequency. Normalizing the product and query vectors makes their sparse dot product equal to cosine similarity.

## 10. Why use sparse matrices?

Most titles contain a few dozen tokens in a much larger vocabulary. Sparse rows store nonzero values and column indices. Dense storage would allocate space for every absent word in every title.

## 11. How does BM25 handle repeated words?

The frequency term approaches a finite ceiling as repetitions increase. Length normalization uses the document length relative to the corpus average. A repeated marketing keyword therefore has less influence than raw count scoring.

## 12. When is BM25 useful?

Specific model names, part numbers and brands frequently have strong lexical evidence. BM25 is also the lightweight default. Exact terminology can fail when a German query and English listing share no words.

## 13. How does Word2Vec represent a product?

The implementation trains CBOW on tokenized sample titles and averages the known vectors of each title. L2 normalization creates a comparable representation. This loses the sequence of words and can dilute a rare key term.

## 14. What happens to an unseen Word2Vec query?

Unknown tokens are skipped. With no recognized tokens mean_vector returns zeros and the positive-score cutoff produces an empty list. This avoids returning arbitrary zero-score rows.

## 15. Why train with one worker?

Parallel training can change the order of updates even with a fixed seed. A single worker and a fixed Python hash seed improve reproducibility. Exact agreement across hardware and libraries is still uncertain.

## 16. Why choose multilingual E5?

It represents queries and passages from different languages in a common space. This makes German requests over English titles feasible without a translation API. Native lexical methods still depend on shared terms.

## 17. Why do E5 prefixes matter?

The model was trained to distinguish query and passage roles. Using the prescribed prefixes makes indexing and online inference consistent. Changing the passage format should invalidate the old embeddings.

## 18. How large is a raw E5 matrix?

There are 48,347 rows and 384 float32 values per row. Multiplying by four bytes gives about 70.8 MiB before a file header. Chroma metadata and graph storage add substantial overhead.

## 19. How do normalized vectors accelerate ranking?

Cosine divides a dot product by the vector norms. Normalizing once during indexing removes the per-query document division. A matrix-vector product then scores eligible products in one operation.

## 20. Why combine Chroma and NumPy?

Chroma persists IDs, documents, attributes and embeddings for recovery. The aligned matrix allows exact dot products over the eligible set. This duplicates storage but avoids losing eligible candidates to approximate neighbor pruning.

## 21. How does interrupted indexing recover?

The builder obtains persisted IDs and skips completed rows. Batches use idempotent upserts. The final matrix is written to a temporary path and replaced after all chunks have been collected.

## 22. How is stale data detected?

The cache key hashes the CSV bytes, model revision and a passage-format marker. Changing one of these selects a different collection and matrix. A code change that alters representation also needs a marker update.

## 23. Why sort by title length before embedding?

Transformer batches pad sequences to the longest input. Similar lengths reduce wasted padding and memory. The later export must restore canonical order by ASIN because build order differs from catalog order.

## 24. Why filter before top k?

Selecting ten expensive items first and removing them later can yield an empty answer even when affordable products exist. ShopSense constructs eligible IDs before ranking and applies that subset to every contributing ranker.

## 25. How does reciprocal rank fusion work?

Each list contributes 1/(60+rank) for its top 100 candidates. Contributions add by row ID. A candidate ranked well by both methods can overtake a single-list leader without normalizing unrelated score scales.

## 26. What is the main RRF trade-off?

It uses only position and ignores score margins. A uniquely strong exact match can lose to a candidate supported by both lists. Evaluate the model-number slice independently before changing the cutoff or constant.

## 27. Can semantic retrieval recognize a no-result query?

An empty eligibility mask yields no results. A nonempty dense space has nearest neighbors even for an unrelated query. A reliable abstention threshold would require labelled development examples and held-out verification.

## 28. What does strict extraction guarantee?

Pydantic checks field names, types, valid bounds and cross-field consistency. This blocks malformed arguments. A valid number can still be semantically wrong, so extraction accuracy requires testing against intended constraints.

## 29. What prevents arbitrary tool execution?

The model can request names in a fixed Python registry. Pydantic validates arguments before dispatch. Invalid requests receive an error and there is no shell, arbitrary URL or general-purpose expression tool.

## 30. How is the model loop bounded?

The code permits four completion rounds and six total requested tools. The final completion omits tools. An oversized batch raises a controlled error, limiting runaway calls and repeated provider costs.

## 31. How is conversation state maintained?

Streamlit retains turns for the current browser session. Only the most recent three are sent back, with truncated answers and ordered identifiers. The HTTP question route starts an independent exchange.

## 32. What protects against malicious titles?

The planner receives bounded titles in an untrusted_title field. The model cannot supply final prose or links, and only retrieved IDs and verified numeric evidence can influence the rendered response. Generated factual prose is discarded. Selection is constrained to retrieved IDs, which also limits unsupported product references.

## 33. How are citations verified?

The canonical Amazon URL is formed from a validated ASIN in the retrieved set. The offline check compares rendered URLs with stored productURL values. It cannot prove the external listing still exists.

## 34. What happens when Groq is unavailable?

The client turns missing credentials, connection failures and provider rate limits into user-facing messages. Search and local comparisons remain usable. A failed dense lookup reports its unavailable index explicitly.

## 35. Why distinguish MCP and FastAPI?

MCP lets a host discover schemas and invoke tools over a managed stdio session. FastAPI exposes typed HTTP routes for conventional clients. Shared handlers keep filtering and lookup logic consistent.

## 36. What does the MCP integration test prove?

It launches the actual server with the test interpreter, performs protocol initialization, lists the registry and invokes five tools. This catches transport, discovery and serialization errors that direct function tests miss.

## 37. What does NDCG reward?

It applies exponential graded gain with a logarithmic rank discount and divides by ideal DCG. A highly relevant product near the top contributes more than a partial match deep in the list. Undefined cases are excluded.

## 38. What is pooled recall's limitation?

Its denominator counts known positives in the union of retrieved candidates. Relevant products missed by every method are invisible. Adding another ranker can expand the pool and change earlier scores.

## 39. What does reciprocal rank omit?

It measures the position of the first relevant hit and ignores later results. It captures time to a first useful answer but cannot distinguish a list with many useful alternatives from one with only a single hit.

## 40. Why split development and held-out queries?

Use the development set for decisions such as preprocessing or fusion depth. Reserve the held-out set for reporting after decisions are fixed. Repeated tuning on held-out results biases the estimate.

## 41. Why report median and P95 separately?

The median reflects typical warm latency. P95 highlights slow cases and can expose long-tail behavior. Small held-out samples make this percentile unstable, so report query counts and timing conditions.

## 42. How would you scale the implementation?

Profile scoring, vector-copy cost and worker memory first. For millions of rows test filtered approximate retrieval against the exact baseline, store labels transactionally, and add authentication and rate limits before public exposure.
