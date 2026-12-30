# Development retrieval at 10

Label source: **ai-assisted**. Timing covers 46 requests per pass. Precision and mrr10_all include every fully graded query. The original three metrics include only pools with positives. See the [protocol](../../docs/evaluation.md) and [per-query results](quality_by_query.csv).

split | method | cleaner | n | p50_ms | p95_ms | build_s | bytes | violations | labelled_queries | ndcg10 | pooled_recall10 | mrr10 | label_source | graded_queries | precision10 | mrr10_all
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
queries | tfidf | units | 46 | 10.534 | 14.796 | 3.368 | 7791598 | 0 | 14 | 0.40435 | 0.30975 | 0.56548 | ai-assisted | 15 | 0.3 | 0.52778
queries | word2vec | units | 46 | 14.35 | 17.041 | 12.261 | 44431596 | 0 | 14 | 0.26648 | 0.19235 | 0.33095 | ai-assisted | 15 | 0.24667 | 0.30889
queries | bm25 | units | 46 | 37.398 | 91.338 | 1.073 | 9502467 | 0 | 14 | 0.46655 | 0.39897 | 0.6369 | ai-assisted | 15 | 0.31333 | 0.59444
queries | dense | units | 46 | 58.64 | 90.458 | 1119.629 | 281500328 | 0 | 14 | 0.68551 | 0.73527 | 0.69048 | ai-assisted | 15 | 0.52 | 0.64444
queries | hybrid | units | 46 | 87.874 | 147.349 | 1120.702 | 291002795 | 0 | 14 | 0.74142 | 0.66887 | 0.77976 | ai-assisted | 15 | 0.48 | 0.72778
queries | tfidf | original | 46 | 10.298 | 15.281 | 0.973 | 6979682 | 0 | 14 | 0.39227 | 0.30592 | 0.57738 | ai-assisted | 15 | 0.29333 | 0.53889
queries | word2vec | original | 46 | 14.954 | 20.198 | 11.154 | 36594596 | 0 | 14 | 0.30302 | 0.21075 | 0.41905 | ai-assisted | 15 | 0.28 | 0.39111
queries | bm25 | original | 46 | 36.341 | 88.492 | 0.738 | 8720523 | 0 | 14 | 0.41915 | 0.30105 | 0.61905 | ai-assisted | 15 | 0.30667 | 0.57778
queries | tfidf | digits | 46 | 12.468 | 18.254 | 1.118 | 7836358 | 0 | 14 | 0.39242 | 0.31395 | 0.51786 | ai-assisted | 15 | 0.30667 | 0.48333
queries | word2vec | digits | 46 | 14.432 | 16.199 | 11.727 | 43827921 | 0 | 14 | 0.26165 | 0.16712 | 0.34524 | ai-assisted | 15 | 0.25333 | 0.32222
queries | bm25 | digits | 46 | 37.725 | 89.281 | 1.066 | 9497448 | 0 | 14 | 0.44313 | 0.37691 | 0.58929 | ai-assisted | 15 | 0.30667 | 0.55
