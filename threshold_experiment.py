"""Choose the cache similarity threshold with evidence.  Run:  python threshold_experiment.py

Pairs labelled True should be cache hits (same meaning); False pairs should NOT be
(different meaning, including same-topic-different-question). The script prints
precision / recall / F1 for several thresholds. Edit PAIRS to add your own.
"""
import csv

import numpy as np

from embedder import embed_query

PAIRS = [
    # (query A, query B, should_be_hit)
    ("space shuttle launch schedule", "when is the next shuttle launch", True),
    ("how do graphics cards render 3D images", "how does a GPU draw 3D graphics", True),
    ("best treatment for migraine headaches", "how can I get rid of a migraine", True),
    ("which team won the hockey playoffs", "who won the NHL playoff series", True),
    ("is there evidence for the existence of god", "can the existence of god be proven", True),
    ("how to encrypt email messages", "ways to send encrypted email", True),
    ("motorcycle won't start in cold weather", "bike engine fails to start when it is cold", True),
    ("buying a used car what to check", "things to inspect when purchasing a second hand car", True),
    ("gun control laws in the united states", "US firearm regulation policy", True),
    ("middle east peace negotiations", "peace talks in the middle east", True),
    ("windows 3.1 printer driver problem", "printer driver not working on windows 3.1", True),
    ("baseball pitcher earned run average", "how is ERA calculated for a pitcher", True),
    ("space shuttle launch schedule", "hockey playoff results", False),
    ("how do graphics cards render 3D images", "best treatment for migraine headaches", False),
    ("is there evidence for the existence of god", "how to encrypt email messages", False),
    ("motorcycle won't start in cold weather", "windows 3.1 printer driver problem", False),
    ("gun control laws in the united states", "baseball pitcher earned run average", False),
    ("buying a used car what to check", "middle east peace negotiations", False),
    # hard negatives: same topic, different question
    ("space shuttle launch schedule", "why did the space shuttle challenger explode", False),
    ("best treatment for migraine headaches", "what causes migraine headaches", False),
    ("how to encrypt email messages", "how to break weak encryption", False),
    ("motorcycle won't start in cold weather", "best motorcycle helmet to buy", False),
    ("buying a used car what to check", "how to sell a car quickly", False),
    ("which team won the hockey playoffs", "who is the best hockey goalie ever", False),
]

THRESHOLDS = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]

if __name__ == "__main__":
    scores = []
    for a, b, should_hit in PAIRS:
        sim = float(np.dot(embed_query(a), embed_query(b)))
        scores.append((sim, should_hit, a, b))

    print("\nSimilarity of each pair (sorted):")
    for sim, should_hit, a, b in sorted(scores, reverse=True):
        print(f"  {sim:.3f}  {'SAME ' if should_hit else 'DIFF '} {a!r} vs {b!r}")

    print(f"\n{'threshold':>10} {'precision':>10} {'recall':>8} {'F1':>6} {'false hits':>11}")
    rows = []
    for t in THRESHOLDS:
        tp = sum(1 for s, y, *_ in scores if s >= t and y)
        fp = sum(1 for s, y, *_ in scores if s >= t and not y)
        fn = sum(1 for s, y, *_ in scores if s < t and y)
        precision = tp / (tp + fp) if tp + fp else 1.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append((t, precision, recall, f1, fp))
        print(f"{t:>10.2f} {precision:>10.2f} {recall:>8.2f} {f1:>6.2f} {fp:>11}")

    best = max(rows, key=lambda r: r[3])
    print(f"\nBest F1 at threshold {best[0]:.2f}. Set CACHE_THRESHOLD in config.py accordingly.")

    with open("threshold_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "precision", "recall", "f1", "false_hits"])
        w.writerows(rows)
