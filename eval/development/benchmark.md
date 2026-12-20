# Warm local retrieval, top 10

split | method | cleaner | n | p50_ms | p95_ms | build_s | bytes | violations | labelled_queries | ndcg10 | pooled_recall10 | mrr10
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
queries | tfidf | units | 46 | 10.534 | 14.796 | 3.368 | 7791598 | 0 | 0 | pending | pending | pending
queries | word2vec | units | 46 | 14.35 | 17.041 | 12.261 | 44431596 | 0 | 0 | pending | pending | pending
queries | bm25 | units | 46 | 37.398 | 91.338 | 1.073 | 9502467 | 0 | 0 | pending | pending | pending
queries | dense | units | 46 | 58.64 | 90.458 | 1119.629 | 281500328 | 0 | 0 | pending | pending | pending
queries | hybrid | units | 46 | 87.874 | 147.349 | 1120.702 | 291002795 | 0 | 0 | pending | pending | pending
queries | tfidf | original | 46 | 10.298 | 15.281 | 0.973 | 6979682 | 0 | 0 | pending | pending | pending
queries | word2vec | original | 46 | 14.954 | 20.198 | 11.154 | 36594596 | 0 | 0 | pending | pending | pending
queries | bm25 | original | 46 | 36.341 | 88.492 | 0.738 | 8720523 | 0 | 0 | pending | pending | pending
queries | tfidf | digits | 46 | 12.468 | 18.254 | 1.118 | 7836358 | 0 | 0 | pending | pending | pending
queries | word2vec | digits | 46 | 14.432 | 16.199 | 11.727 | 43827921 | 0 | 0 | pending | pending | pending
queries | bm25 | digits | 46 | 37.725 | 89.281 | 1.066 | 9497448 | 0 | 0 | pending | pending | pending
