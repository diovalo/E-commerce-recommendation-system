# Runtime and API notes

ChromaDB persists the E5 embeddings and metadata. NumPy performs exact runtime retrieval over eligible vectors in a memory-mapped export. The reported dense and hybrid timings measure this path. No ANN performance claim is made.

Public mode is the default. It hides the labelling tab and guards the writer. Compose uses a read-only model cache and a shared quota volume. It excludes the research labels and historical results from images. To label data locally on a trusted machine, set both SHOPSENSE_MODE=research and SHOPSENSE_ALLOW_LABELS=1 before starting Streamlit on loopback. Never use these settings for public traffic.

POST /search accepts min_price, max_price, min_stars and max_stars. Each endpoint has a corresponding boolean with the suffix _inclusive, default true. For example, {"query":"headphones","max_price":50,"max_price_inclusive":false,"min_stars":4,"min_stars_inclusive":false} requires a price below 50 and a rating above 4. POST /ask accepts language (en or de) and explain (default false). Chat sends product titles as untrusted structured data. Final citations and numbers are always constructed locally.

Run the offline suite with python -m pytest -q --ignore=tests/test_index.py using requirements-ci.txt. Dockerfile.ci verifies the same dependencies without copying the dataset, models, .env or indexes. The default local pytest run additionally checks available E5 artifacts.

Use python -m eval.run_eval --warmups 2 --repeats 3 --seed 42 for [development results](../eval/development/benchmark.md). The [original reports](../eval/results/benchmark.md) remain separate. Development scores use AI-assisted judgments by default. See [evaluation](evaluation.md) for the abstention experiment.
