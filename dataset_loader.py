from sklearn.datasets import fetch_20newsgroups

from config import MIN_DOC_CHARS


def load_dataset(return_labels=False):
    """Load 20 Newsgroups and drop empty / very short documents.

    Returns the list of texts, or (texts, labels) when return_labels=True.
    Labels stay aligned with the texts after filtering.
    """
    print("Fetching 20 Newsgroups dataset...")

    dataset = fetch_20newsgroups(
        subset="all",
        remove=("headers", "footers", "quotes"),
    )

    texts, labels = [], []
    for text, label in zip(dataset.data, dataset.target):
        cleaned = text.strip() if text else ""
        if len(cleaned) >= MIN_DOC_CHARS:
            texts.append(cleaned)
            labels.append(int(label))

    print(f"Loaded {len(texts)} documents (dropped {len(dataset.data) - len(texts)} short/empty).")

    if return_labels:
        return texts, labels
    return texts
