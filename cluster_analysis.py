"""Inspect the fuzzy clusters.  Run:  python cluster_analysis.py"""
from collections import Counter, defaultdict

import numpy as np


def analyze_clusters(texts, embeddings, cluster_model, labels=None, label_names=None):
    memberships = cluster_model.membership(embeddings)
    dominant = memberships.argmax(axis=1)
    confidence = memberships.max(axis=1)

    groups = defaultdict(list)
    for i, c in enumerate(dominant):
        groups[int(c)].append(i)

    print("\nCluster summary")
    print(f"Boundary documents (top membership < 0.5): {int((confidence < 0.5).sum())} of {len(texts)}")

    for cid in sorted(groups):
        idx = groups[cid]
        print(f"\nCluster {cid}: {len(idx)} documents")
        if labels is not None:
            counts = Counter(labels[i] for i in idx).most_common(2)
            names = [(label_names[k] if label_names else k, n) for k, n in counts]
            purity = counts[0][1] / len(idx)
            print(f"  main categories: {names}  (purity {purity:.2f})")
        for i in idx[:3]:
            print("  -", texts[i][:120].replace("\n", " "))


if __name__ == "__main__":
    from sklearn.datasets import fetch_20newsgroups

    from dataset_loader import load_dataset
    from embedder import load_or_create_embeddings
    from fuzzy_cluster import FuzzyCluster

    texts, labels = load_dataset(return_labels=True)
    embeddings = load_or_create_embeddings(texts)
    model = FuzzyCluster()
    model.fit(embeddings)
    names = fetch_20newsgroups(subset="all").target_names
    analyze_clusters(texts, embeddings, model, labels, names)
