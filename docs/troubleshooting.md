# Troubleshooting

- On this machine plain python resolves to MSYS. Use .venv/Scripts/python.exe from the repository root. Check dependencies with python -m pip check.
- Missing E5 weights or matrix means dense and hybrid cannot run. Run fetch_model.py and python -m src.shopsense.index. Interrupted runs resume by ASIN. Keep a single writer. If model revision changes, archive the cache and rebuild both artifacts together.
- A title alignment error means the legacy CSV no longer matches the original cleaner. Restore matching artifacts or deliberately rebuild with precompute.py. This overwrites models. Never join legacy row numbers to the larger search frame.
- For HTTP 429 wait for the account limit to reset. For 401 check the local key configuration privately. Offline search requires no key.
- For MCP startup failures check the absolute interpreter path and working directory. Keep stdout reserved for JSON-RPC. Run python -m pytest tests/test_protocols.py.
- Docker CLI alone cannot run containers. Start the Docker Desktop Linux engine, check docker info, then docker compose config --quiet before building. The bind-mounted .local directory needs the aligned matrix and model files.
- For the AI-assisted benchmark run `python -m eval.rescore` against the matching saved rankings and pool. For independent human grades follow the [review protocol](evaluation.md#independent-human-review).
