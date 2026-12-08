# Semantic Search with Fuzzy Clustering and a Semantic Cache

A FastAPI service that searches the **20 Newsgroups** dataset by meaning, not keywords. It combines
sentence embeddings, a FAISS vector index, fuzzy (soft) clustering, and a semantic cache built from scratch.

> This project uses 20 Newsgroups. It is not connected to a real trademark database.

## How it works

```text
Startup:  load dataset -> embed documents (saved to .cache/) -> build FAISS index -> fit GMM clusters

Query:    embed query -> cluster probabilities -> look in cache (top clusters only)
              hit  -> return cached results
              miss -> FAISS top-k search -> store in cache -> return results
```

| Part | Choice | Why |
|---|---|---|
| Embeddings | `all-MiniLM-L6-v2` (384-d, normalized) | Small, fast, good quality for sentence-level similarity |
| Vector store | FAISS `IndexFlatIP` | Exact search; with normalized vectors, inner product = cosine similarity. ~18k vectors is small enough for exact search. For millions you would switch to an approximate index (IVF/HNSW). |
| Clustering | Gaussian Mixture Model, diagonal covariance, 20 components | Gives a probability for every cluster (soft membership). 20 matches the 20 known categories; `select_clusters.py` compares other values. |
| Cache | Custom in-memory cache | See below |
| API | FastAPI | Typed requests, automatic `/docs` |

### Semantic cache

- A hit needs cosine similarity >= `CACHE_THRESHOLD` (default 0.85) **and** a cached entry with at least `top_k` results.
- **Cluster-aware lookup:** entries are stored in buckets by dominant cluster. A query is compared only against the buckets of its **top 2 clusters** (covering queries near a cluster boundary), not the whole cache.
- **Bounded size:** at most `CACHE_MAX_ENTRIES` (1000) entries; the least recently used is evicted.
- Thread-safe; hit/miss/eviction statistics at `/cache/stats`. Lives in memory and resets on restart.

### Data cleaning

Headers, footers and quoted text are removed, and documents shorter than 50 characters are dropped (many posts are nearly empty after cleaning). Embeddings are computed once and saved in `.cache/`, so restarts are fast.

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
uvicorn main:app
```

The first start downloads the dataset and model and embeds all documents (several minutes). Later starts reuse the saved embeddings. Open http://127.0.0.1:8000/docs.

Try `POST /query` with `{"query": "space shuttle launch"}`, then `{"query": "NASA rocket mission"}` and check `cache_hit`.
Avoid `--reload` for normal use: it restarts the app (and reloads everything) on each file save.

Docker: `docker build -t semantic-search .` then `docker run -p 8000:8000 semantic-search`.

## API

| Endpoint | Purpose |
|---|---|
| `GET /` | Health check |
| `POST /query` | Body: `{"query": "...", "top_k": 5}` (`top_k` 1-10) |
| `GET /cache/stats` | `total_entries`, `hit_count`, `miss_count`, `hit_rate`, `evictions`, `max_entries`, `threshold` |
| `DELETE /cache` | Clear the cache and reset statistics |

`POST /query` response:

```json
{
  "query": "space exploration and satellites",
  "cache_hit": false,
  "matched_query": null,
  "similarity_score": 0.0,
  "result": [{"document_id": 125, "similarity_score": 0.82, "text": "..."}],
  "dominant_cluster": 3,
  "top_clusters": [{"cluster": 3, "probability": 0.71}, {"cluster": 8, "probability": 0.2}]
}
```

`similarity_score` at the top level is the similarity to the best *cached* query (0 when nothing comparable is cached). `top_clusters` shows the fuzzy membership of the query. Values above are illustrative.

## Experiments (run these and record your results)

```bash
python select_clusters.py        # BIC and NMI-vs-true-labels for k = 5..30  -> justifies N_CLUSTERS
python threshold_experiment.py   # precision/recall/F1 of cache thresholds on labelled query pairs -> justifies CACHE_THRESHOLD
python cluster_analysis.py       # per-cluster sizes, main categories, boundary documents
```

Settings live in `config.py`. Add your measured results here after running the scripts.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

Tests run offline using a fake embedding model and synthetic documents. They cover the cache (hits, misses, cluster buckets, LRU eviction, `top_k` rules), the API (validation, stats, clear), and that FAISS results match brute force.

## Limitations

- Exact search and an in-memory cache do not scale to very large corpora or multiple servers (would need an approximate index and a shared cache such as Redis).
- The cache threshold is a single global value; it works best when tuned with `threshold_experiment.py`.
