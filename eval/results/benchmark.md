# Warm local retrieval, top 10

split | method | cleaner | n | p50_ms | p95_ms | build_s | bytes | violations | labelled_queries | ndcg10 | pooled_recall10 | mrr10
--- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---
queries | tfidf | units | 40 | 10.574 | 14.067 | 3.988 | 7791598 | 0 | 0 | pending | pending | pending
heldout_queries | tfidf | units | 10 | 10.903 | 14.582 | 3.988 | 7791598 | 0 | 0 | pending | pending | pending
queries | word2vec | units | 40 | 14.429 | 18.158 | 13.806 | 44431596 | 0 | 0 | pending | pending | pending
heldout_queries | word2vec | units | 10 | 14.634 | 16.002 | 13.806 | 44431596 | 0 | 0 | pending | pending | pending
queries | bm25 | units | 40 | 38.208 | 62.833 | 1.074 | 9502467 | 0 | 0 | pending | pending | pending
heldout_queries | bm25 | units | 10 | 38.272 | 59.31 | 1.074 | 9502467 | 0 | 0 | pending | pending | pending
queries | dense | units | 40 | 52.17 | 64.872 | 1119.629 | 281500328 | 0 | 0 | pending | pending | pending
heldout_queries | dense | units | 10 | 52.117 | 63.091 | 1119.629 | 281500328 | 0 | 0 | pending | pending | pending
queries | hybrid | units | 40 | 82.794 | 117.047 | 1120.703 | 291002795 | 0 | 0 | pending | pending | pending
heldout_queries | hybrid | units | 10 | 87.841 | 110.672 | 1120.703 | 291002795 | 0 | 0 | pending | pending | pending
queries | tfidf | original | 40 | 10.336 | 15.472 | 1.019 | 6979682 | 0 | 0 | pending | pending | pending
heldout_queries | tfidf | original | 10 | 11.98 | 14.972 | 1.019 | 6979682 | 0 | 0 | pending | pending | pending
queries | word2vec | original | 40 | 14.321 | 16.27 | 11.032 | 36594596 | 0 | 0 | pending | pending | pending
heldout_queries | word2vec | original | 10 | 14.268 | 15.158 | 11.032 | 36594596 | 0 | 0 | pending | pending | pending
queries | bm25 | original | 40 | 36.262 | 65.373 | 0.763 | 8720523 | 0 | 0 | pending | pending | pending
heldout_queries | bm25 | original | 10 | 31.492 | 59.95 | 0.763 | 8720523 | 0 | 0 | pending | pending | pending
queries | tfidf | digits | 40 | 10.556 | 15.588 | 1.113 | 7836358 | 0 | 0 | pending | pending | pending
heldout_queries | tfidf | digits | 10 | 10.104 | 11.645 | 1.113 | 7836358 | 0 | 0 | pending | pending | pending
queries | word2vec | digits | 40 | 14.316 | 17.316 | 12.607 | 43827921 | 0 | 0 | pending | pending | pending
heldout_queries | word2vec | digits | 10 | 14.563 | 15.293 | 12.607 | 43827921 | 0 | 0 | pending | pending | pending
queries | bm25 | digits | 40 | 36.223 | 80.137 | 1.047 | 9497448 | 0 | 0 | pending | pending | pending
heldout_queries | bm25 | digits | 10 | 37.821 | 63.223 | 1.047 | 9497448 | 0 | 0 | pending | pending | pending
