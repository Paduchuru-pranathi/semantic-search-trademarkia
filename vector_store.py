import faiss
import numpy as np


class VectorStore:
    """FAISS index over the document embeddings.

    Embeddings are L2-normalized, so inner product == cosine similarity.
    IndexFlatIP is an exact (brute-force) index: ~18k vectors is small enough that
    exact search is fast and gives perfect recall. For millions of vectors you would
    switch to an approximate index (IVF / HNSW) with the same interface.
    """

    def __init__(self, embeddings):
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query_embedding, k):
        query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        k = min(k, self.index.ntotal)
        scores, ids = self.index.search(query, k)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def __len__(self):
        return self.index.ntotal
