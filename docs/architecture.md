# Runtime architecture

```mermaid
flowchart TD
  CSV[Sample CSV] --> E[Validated catalog]
  E --> B[Batch E5 encoder]
  B --> C[(Persistent Chroma)]
  C --> M[Aligned normalized matrix]
  E --> L[Lexical indexes and Word2Vec]
  UI[Streamlit] --> R[Shared Python tools]
  API[FastAPI] --> R
  MCP[stdio MCP] --> R
  UI --> A[Groq tool planner]
  API --> A
  A --> R
  R --> F[Metadata eligibility]
  F --> L
  F --> M
  R --> P[Legacy recommendation rows]
  L --> H[Ranked rows or RRF]
  M --> H
  H --> S[ASIN sources and deterministic facts]
```

The services run independently. Streamlit calls Python directly and needs no running HTTP API. The MCP client starts its own subprocess. Each process owns its in-memory caches. Size memory for one worker first. Query vectors and corpus vectors use the same local model revision. Chroma stores documents, metadata and embeddings. Online exact search uses a read-only NumPy export to avoid approximate filtering errors. A live Chroma daemon is unnecessary.

## Trust boundaries

Only the Groq client reads the API key. Keep the local API on loopback. It has no user authentication. A shared SQLite ledger caps search and provider calls per rolling minute and day. User prompts, chat context and a limited set of returned fields go to Groq. Tools send up to 160 characters of each title as untrusted_title data. The selection parser limits output to known candidate IDs and checks optional evidence against the records. Generated prose is discarded and only valid returned ASINs can affect ordering. Remote images and outbound Amazon links contact third parties. Human labels are local CSV data for one operator. Do not expose the labelling UI publicly.

## MCP stdio

Register a server in a compatible client's configuration. Replace paths with absolute paths and ensure the working directory is the repository root.

```json
{"mcpServers":{"shopsense":{"command":"D:/E-commerce recommendation system/.venv/Scripts/python.exe","args":["D:/E-commerce recommendation system/mcp_server.py"],"cwd":"D:/E-commerce recommendation system"}}}
```

Use tools/list after initialization. Example tools/call params follow.

```json
{"name":"search_products","arguments":{"request":{"query":"headphones","max_price":50,"method":"bm25"}}}
{"name":"get_product_details","arguments":{"asin":"B0B4GK4FVX"}}
{"name":"compare_products","arguments":{"asins":["B0B4GK4FVX","B000000000"]}}
{"name":"find_similar_products","arguments":{"asin":"B0B4GK4FVX","method":"w2v"}}
{"name":"get_category_statistics","arguments":{"category":"Abrasive & Finishing Products"}}
```

Replace the example second identifier with an ASIN returned by search. Unknown products yield no rows. The protocol integration test discovers all five tools and invokes each using two real catalog identifiers.
