from contextlib import asynccontextmanager
from types import SimpleNamespace

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from dataset_loader import load_dataset
from embedder import embed_query, load_or_create_embeddings
from fuzzy_cluster import FuzzyCluster
from semantic_cache import SemanticCache
from vector_store import VectorStore

# Everything heavy is built once at startup and kept here.
state = SimpleNamespace(texts=None, embeddings=None, store=None, clusters=None, cache=None)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    print("Loading dataset...")
    state.texts = load_dataset()

    state.embeddings = load_or_create_embeddings(state.texts)

    print("Building FAISS index...")
    state.store = VectorStore(state.embeddings)

    print("Training clustering model...")
    state.clusters = FuzzyCluster()
    state.clusters.fit(state.embeddings)

    state.cache = SemanticCache()
    print("Ready.")
    yield


app = FastAPI(title="Semantic Search with Fuzzy Clustering and Semantic Cache", lifespan=lifespan)


class Query(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=10)


@app.get("/")
def home():
    return {"message": "Semantic Search API is running", "docs": "/docs"}


@app.post("/query")
def query(q: Query):
    search_text = q.query.strip()
    if not search_text:
        raise HTTPException(status_code=400, detail="Query cannot be empty")

    embedding = embed_query(search_text)

    # Soft cluster membership for THIS query (also used to narrow the cache lookup).
    probabilities = state.clusters.membership_one(embedding)
    ranked = np.argsort(probabilities)[::-1]
    dominant = int(ranked[0])
    top_clusters = [
        {"cluster": int(c), "probability": round(float(probabilities[c]), 4)}
        for c in ranked[:3]
    ]

    lookup_clusters = [int(c) for c in ranked[: config.CACHE_LOOKUP_CLUSTERS]]
    hit, item, similarity = state.cache.search(embedding, lookup_clusters, q.top_k)

    if hit:
        return {
            "query": search_text,
            "cache_hit": True,
            "matched_query": item["query"],
            "similarity_score": float(similarity),
            "result": item["result"][: q.top_k],
            "dominant_cluster": dominant,
            "top_clusters": top_clusters,
        }

    results = [
        {
            "document_id": doc_id,
            "similarity_score": score,
            "text": state.texts[doc_id][:1000],
        }
        for doc_id, score in state.store.search(embedding, q.top_k)
    ]

    state.cache.add(search_text, embedding, results, dominant, q.top_k)

    return {
        "query": search_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(similarity),
        "result": results,
        "dominant_cluster": dominant,
        "top_clusters": top_clusters,
    }


@app.get("/cache/stats")
def cache_stats():
    return state.cache.stats()


@app.delete("/cache")
def clear_cache():
    state.cache.clear()
    return {"message": "Cache cleared successfully"}
