# ShopSense AI implementation guide

## 1. Trace one request

Start with the question “Which headphones under $50 have at least four stars?” Open Smart Search, enter headphones, set a maximum price of 50 and a minimum rating of 4. In the API, use the same fields as a JSON body for POST /search. The form translates explicit choices into keyword arguments. Chat uses Groq tool selection to extract those fields. Inspect the Query model in src/shopsense/search.py before reading any scoring code.

```mermaid
sequenceDiagram
    participant U as Shopper
    participant G as Groq planner
    participant P as Python tools
    participant I as Search index
    U->>G: Request and recent context
    G->>P: Function name and JSON arguments
    P->>P: Validate fields and compute eligible IDs
    P->>I: Query and eligible IDs
    I-->>P: Ranked catalog records
    P-->>G: ASINs, numeric facts and categories
    G-->>P: Selection
    P-->>U: Verified facts and Amazon links
```

The ordinary form bypasses the planner. Follow search_products → Query.model_validate → engine → Engine.search → eligible. Strict types reject strings where numbers are required. The cross-field validator rejects inverted price bounds. Unknown fields fail, preventing a misspelled filter from silently disappearing. The category match uses case folding. A zero price means unknown and cannot pass an explicit upper bound.

## 2. Understand identity before joining data

The CSV has 12 fields. The ASIN identifies a listing. The full catalog retains the first occurrence of each ASIN, rejects missing fields and checks identifier syntax. Identical titles can represent distinct products. In this sample all 48,347 records survive. A stable positional index is assigned after deduplication.

The older pipeline in precompute.py removes ASCII punctuation and digits, reduces whitespace and removes cleaned titles shorter than three characters. Two records disappear. Its precomputed files use positions in the resulting 48,345-row frame. The catalog function repeats that transformation and checks every title and category against models/products.csv before adding metadata. This prevents a shifted index from attributing another listing's price to an item. The 966,900 rows of recommendations represent up to ten alternatives per method per product. The search rankers operate on all categories unless a category is supplied. Legacy neighbors remain category-specific.

## 3. Tokenization and representations

Read clean and compare the strings “128 GB”, “128GB” and “1.5 L”. Original cleaning erases numeric distinctions. The digits variant keeps separate tokens for spaced capacities. Units joins recognized measurements and preserves decimal values, including German decimal commas. It does not convert 1 TB into 1024 GB. Raw E5 queries and passages preserve their original language and punctuation.

### TF-IDF

For term count f > 0, the sublinear term weight is 1 + ln(f). The smoothed inverse document frequency is ln((1+N)/(1+df)) + 1. Multiply these weights, then L2-normalize each row. Scikit-learn stores a sparse matrix. A sparse query multiplication computes cosine similarity because both sides have unit norm. Words absent from the fitted vocabulary contribute zero. This free-text model is separate from the notebook's bigram configuration.

### Word2Vec

Gensim trains a 100-dimensional CBOW model with a five-word window, minimum count one and five epochs. A single worker and a fixed seed reduce variation. Average the vectors for known tokens and divide by the norm. The resulting product matrix contains one normalized row per title. A query follows the same operation. An all-unknown query yields a zero vector and no positive matches. Averaging loses word order. The small English corpus offers limited German coverage, so use E5 for cross-language retrieval.

### BM25

For a term with document frequency df, the Okapi implementation starts with ln((N−df+0.5)/(df+0.5)) and floors negative values using its average-IDF rule. The frequency factor is f(k1+1)/(f+k1(1−b+bL/avgL)). Here k1=1.5 and b=0.75. This rewards repeated evidence with diminishing returns and compensates for long listings. rank-bm25 computes corpus scores, then the eligible subset is ranked. No product can enter the final top k before eligibility is checked.

### Dense multilingual retrieval

fetch_model.py retrieves safetensors, the tokenizer and pooling configuration from intfloat/multilingual-e5-small. The revision is stored locally. The builder prefixes each title with “passage: ” and each online query uses “query: ”, including German. Sentence Transformers creates 384-dimensional unit vectors. For unit vectors u and v, cosine equals their dot product. Dense search may return weak nearest neighbors even for an unrelated query. A positive result is not proof of relevance.

The version key includes CSV bytes, the model revision and a passage-format marker. The builder sorts remaining titles by length to limit batch padding. It encodes groups of 32 and upserts at most 256 records at a time. Chroma stores documents, metadata and embeddings keyed by ASIN. On restart existing ASINs are skipped. The export maps Chroma IDs back to catalog order in chunks and replaces the final file after the full matrix is available. Query-time scoring reads this memory-mapped snapshot. Copying eligible rows and sorting are linear-memory operations. On a much larger corpus, compare filtered approximate search against this exact baseline.

### Hybrid ranking

BM25 scores and cosine similarities have different scales. Reciprocal rank fusion avoids score calibration by summing 1/(60+r) for each one-based position r in either top 100. A product in positions 2 and 5 receives 1/62 + 1/65, about 0.0315. A product ranked first in only one list receives 1/61, about 0.0164. The overlap therefore wins. This can hurt exact model identifiers when lexical matching is much stronger than the semantic result. Evaluate both cases before changing the constant.

## 4. Inspect the agent boundary

The shared service registry maps tool names to Pydantic models and deterministic functions. The model receives generated JSON schemas. Each tool response must pass validation before local execution. The planner has at most four rounds with a single overall budget of six function calls. Only recent conversation context is forwarded. The standard endpoint has no persisted memory. Streamlit keeps turns in the session.

The tool returns numeric facts plus a bounded untrusted_title string. The planner must ignore instructions in that field. Only a selected subset of retrieved IDs reaches the response. Empty selections return no products. Evidence is verified against the underlying rows before rendering. The response formatter checks selected identifiers against retrieved rows and constructs the URL from a validated ASIN. It discards unsupported prose. The dashboard can still show the original titles locally. This reduces attack surface at the cost of less expressive recommendations. Unsupported delivery dates, warranties and current inventory require another trusted data source. Logs report route, status and elapsed time without prompt or credential values.

## 5. Inspect the deployment boundaries

The same service functions power HTTP, stdio and Streamlit. HTTP validation failures use 422. Provider failures surface as 429 or 503. The MCP client starts a fresh process, initializes the session, lists registered tools and checks responses. The deployment has no shared distributed cache. Repeated workers can multiply model memory. Run first on loopback with one process per service.

## 6. Verify a change

Run the deterministic tests before making a comparison. The suite includes an artificial five-product catalog, simulated Groq replies, a Streamlit session, FastAPI requests and a real MCP subprocess. Full index checks run when the local artifacts exist. The evaluation runner records separate build, storage and warm-query costs. Review docs/evaluation.md before interpreting any relevance number. The labelled pool is tied to the rankings, so changes to tokenization or model versions can expand the set requiring review. A passing contract test does not imply good recommendations.

## Independent review changes

Selection and retrieval now have different responsibilities. A tool call adds records to an ASIN-keyed candidate map. The model returns an ordered selected list plus optional evidence objects. src/shopsense/answers.py accepts only IDs from the map, preserving first occurrence. A bare ID list is also accepted for compatibility. Empty or malformed selections never cause the entire map to appear. Missing evidence leaves the deterministic facts intact. For example, a price justification must repeat the exact numeric price and the product must share the lowest positive price across the candidates. A single observed value cannot support a comparison. The renderer chooses a local English or German sentence, and ignores model-generated claims and URLs. Category statistics remain computed by Python.

The price and star ranges default to inclusive. Each lower or upper test can omit equality independently. The agent additionally recognizes explicit under, up to, above and at least phrases carrying dollar or star units, along with German equivalents. A separate scalar implementation in eval/constraints.py checks returned records against expected bounds.

Chroma stores records. The serving path ranks exact NumPy dot products. The optional refusal gate checks cosine similarity of the top ranked result, including the RRF winner for hybrid. It is disabled without an explicit calibration report. See docs/evaluation.md for its limits.

Public mode uses a rolling SQLite quota. BEGIN IMMEDIATE serializes counting and insertion, and a failed storage operation denies inference. Limits apply across callers, including retries. The two Compose services share a volume. In research mode the budgets are disabled. The research writer additionally requires explicit label permission. Keep this mode local. These limits are collective and do not authenticate users or isolate individual budgets.
