import numpy as np
from sklearn.mixture import GaussianMixture

import config


class FuzzyCluster:
    """Soft clustering with a Gaussian Mixture Model.

    Every document/query gets a probability for each cluster (rows sum to 1),
    instead of being forced into one hard cluster.
    """

    def __init__(self, n_clusters=config.N_CLUSTERS):
        self.n_clusters = n_clusters
        self.model = GaussianMixture(
            n_components=n_clusters,
            covariance_type="diag",
            random_state=42,
            reg_covar=1e-5,
            max_iter=100,
        )
        self.is_fitted = False

    def _training_sample(self, embeddings):
        # A sample keeps training time reasonable.
        if len(embeddings) > config.CLUSTER_FIT_SAMPLE:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(embeddings), size=config.CLUSTER_FIT_SAMPLE, replace=False)
            return embeddings[idx]
        return embeddings

    def fit(self, embeddings):
        self.model.fit(self._training_sample(embeddings))
        self.is_fitted = True

    def _check(self):
        if not self.is_fitted:
            raise RuntimeError("Model is not trained.")

    def membership(self, embeddings):
        """Cluster probabilities for many embeddings: shape (n, n_clusters)."""
        self._check()
        return self.model.predict_proba(embeddings)

    def membership_one(self, embedding):
        """Cluster probabilities for one embedding: shape (n_clusters,)."""
        self._check()
        return self.model.predict_proba(np.asarray(embedding).reshape(1, -1))[0]

    def dominant_cluster(self, embedding):
        return int(np.argmax(self.membership_one(embedding)))

    def bic(self, embeddings):
        """Bayesian Information Criterion on a sample (lower is better)."""
        self._check()
        return float(self.model.bic(self._training_sample(embeddings)))
