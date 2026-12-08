"""Compare different cluster counts.  Run:  python select_clusters.py

For each k it reports BIC (lower is better; computed on a sample) and, because 20 Newsgroups
has known categories, NMI between the clusters and the true labels (higher is better).
Use the table to justify N_CLUSTERS in config.py.
"""
from sklearn.metrics import normalized_mutual_info_score

from dataset_loader import load_dataset
from embedder import load_or_create_embeddings
from fuzzy_cluster import FuzzyCluster

CANDIDATES = [5, 10, 15, 20, 25, 30]

if __name__ == "__main__":
    texts, labels = load_dataset(return_labels=True)
    embeddings = load_or_create_embeddings(texts)

    print(f"\n{'k':>4} {'BIC':>14} {'NMI vs labels':>15}")
    rows = []
    for k in CANDIDATES:
        model = FuzzyCluster(n_clusters=k)
        model.fit(embeddings)
        predicted = model.membership(embeddings).argmax(axis=1)
        nmi = normalized_mutual_info_score(labels, predicted)
        bic = model.bic(embeddings)
        rows.append((k, bic, nmi))
        print(f"{k:>4} {bic:>14.0f} {nmi:>15.3f}")

    print(f"\nLowest BIC: k={min(rows, key=lambda r: r[1])[0]}   Highest NMI: k={max(rows, key=lambda r: r[2])[0]}")
