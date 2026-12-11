#!/usr/bin/env python3
"""Module that standardizes tabular data using Scikit-learn."""
from sklearn import preprocessing


def Standardize(X):
    """Standardize features to zero mean and unit variance.

    Args:
        X (numpy.ndarray): tabular data of shape (n_samples, n_features)

    Returns:
        numpy.ndarray: standardized data with the same shape as X
    """
    return preprocessing.StandardScaler().fit_transform(X)
