import threading
from collections import OrderedDict

import numpy as np

import config


def _unit(vector):
    v = np.asarray(vector, dtype=np.float32).copy()
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


class SemanticCache:
    """In-memory semantic cache, built from scratch (no Redis or external service).

    - Entries are grouped into buckets by their dominant cluster. A lookup only compares
      against the buckets of the query's top clusters instead of scanning every entry.
      (Checking the top 2 clusters, not just 1, covers queries near a cluster boundary.)
    - Size is capped: when full, the least recently used entry is evicted.
    - A hit requires cosine similarity >= threshold, and the cached entry must hold at
      least as many results as the new request asked for (top_k).
    """

    def __init__(self, threshold=config.CACHE_THRESHOLD, max_entries=config.CACHE_MAX_ENTRIES):
        self.threshold = threshold
        self.max_entries = max_entries

        self._entries = OrderedDict()   # entry_id -> entry, oldest-used first
        self._buckets = {}              # cluster -> set of entry_ids
        self._next_id = 0
        self._lock = threading.RLock()

        self.hit_count = 0
        self.miss_count = 0
        self.eviction_count = 0

    def search(self, embedding, clusters, top_k=5):
        """Return (hit, entry, best_similarity)."""
        query = _unit(embedding)

        with self._lock:
            candidates = []
            for cluster in clusters:
                for entry_id in self._buckets.get(cluster, ()):
                    if self._entries[entry_id]["top_k"] >= top_k:
                        candidates.append(entry_id)

            best_similarity = 0.0
            best_id = None
            if candidates:
                matrix = np.stack([self._entries[i]["embedding"] for i in candidates])
                similarities = matrix @ query
                best = int(np.argmax(similarities))
                best_similarity = float(similarities[best])
                best_id = candidates[best]

            if best_id is not None and best_similarity >= self.threshold:
                self._entries.move_to_end(best_id)   # mark as recently used
                self.hit_count += 1
                return True, self._entries[best_id], best_similarity

            self.miss_count += 1
            return False, None, best_similarity

    def add(self, query, embedding, result, cluster, top_k=5):
        vector = _unit(embedding)

        with self._lock:
            # Drop an older entry for the same query that holds fewer results (superseded).
            for entry_id in list(self._buckets.get(cluster, ())):
                old = self._entries[entry_id]
                if old["top_k"] <= top_k and float(old["embedding"] @ vector) >= 0.999:
                    self._remove(entry_id)

            entry_id = self._next_id
            self._next_id += 1
            self._entries[entry_id] = {
                "query": query,
                "embedding": vector,
                "result": result,
                "cluster": cluster,
                "top_k": top_k,
            }
            self._buckets.setdefault(cluster, set()).add(entry_id)

            while len(self._entries) > self.max_entries:
                oldest_id = next(iter(self._entries))
                self._remove(oldest_id)
                self.eviction_count += 1

    def _remove(self, entry_id):
        entry = self._entries.pop(entry_id)
        bucket = self._buckets.get(entry["cluster"])
        if bucket is not None:
            bucket.discard(entry_id)
            if not bucket:
                del self._buckets[entry["cluster"]]

    def stats(self):
        with self._lock:
            total = self.hit_count + self.miss_count
            return {
                "total_entries": len(self._entries),
                "hit_count": self.hit_count,
                "miss_count": self.miss_count,
                "hit_rate": self.hit_count / total if total > 0 else 0.0,
                "evictions": self.eviction_count,
                "max_entries": self.max_entries,
                "threshold": self.threshold,
            }

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._buckets.clear()
            self.hit_count = 0
            self.miss_count = 0
            self.eviction_count = 0
