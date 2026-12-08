import hashlib
import os

import numpy as np

import config

_model = None


def _get_model():
    """Load the SentenceTransformer model on first use (not at import time)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(config.MODEL_NAME)
    return _model


def embed_text(texts):
    embeddings = _get_model().encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def embed_query(query):
    embedding = _get_model().encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )[0]
    return np.asarray(embedding, dtype=np.float32)


def _fingerprint(texts):
    """Hash of model name + document contents, so a changed dataset never reuses stale embeddings."""
    h = hashlib.sha1(config.MODEL_NAME.encode())
    h.update(str(len(texts)).encode())
    for t in texts:
        h.update(t.encode("utf-8", "ignore"))
        h.update(b"\0")
    return h.hexdigest()[:16]


def load_or_create_embeddings(texts):
    """Embed all documents once and reuse the saved .npy file on later runs."""
    os.makedirs(config.EMBED_CACHE_DIR, exist_ok=True)
    path = os.path.join(config.EMBED_CACHE_DIR, f"embeddings_{_fingerprint(texts)}.npy")

    if os.path.exists(path):
        print(f"Loading saved embeddings from {path}")
        return np.load(path)

    print("Creating embeddings (first run only)...")
    embeddings = embed_text(texts)
    np.save(path, embeddings)
    return embeddings
