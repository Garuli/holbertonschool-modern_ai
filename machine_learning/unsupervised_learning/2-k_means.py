#!/usr/bin/env python3
"""Module that clusters tabular data with K-Means using Scikit-learn."""
from sklearn import cluster


def K_Means(X, n_clusters, random_state):
    """Create and fit a K-Means clustering model.

    Args:
        X (numpy.ndarray): tabular data of shape (n_samples, n_features)
        n_clusters (int): number of clusters to find
        random_state (int): random seed for reproducibility

    Returns:
        sklearn.cluster.KMeans: K-Means instance fitted on X
    """
    model = cluster.KMeans(n_clusters=n_clusters,
                           random_state=random_state)
    model.fit(X)
    return model
