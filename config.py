"""Central settings. Change values here instead of hunting through the code."""

# Embedding model (384-dimensional, normalized vectors)
MODEL_NAME = "all-MiniLM-L6-v2"

# Folder where document embeddings are saved so restarts don't re-embed everything
EMBED_CACHE_DIR = ".cache"

# Documents shorter than this (after stripping headers/footers/quotes) are dropped.
# 20 Newsgroups has many near-empty posts that only add noise to search results.
MIN_DOC_CHARS = 50

# Fuzzy clustering (Gaussian Mixture Model).
# 20 matches the 20 labelled newsgroup categories. Verify with `python select_clusters.py`.
N_CLUSTERS = 20
CLUSTER_FIT_SAMPLE = 5000

# Semantic cache
CACHE_THRESHOLD = 0.85        # minimum cosine similarity for a cache hit
CACHE_MAX_ENTRIES = 1000      # least-recently-used entries are evicted beyond this
CACHE_LOOKUP_CLUSTERS = 2     # a query is compared against cache entries in its top-N clusters
