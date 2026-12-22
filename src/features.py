def add_features(X):
    """Dodaje cechy wyliczone z pomiarów."""
    X = X.copy()

    X["missing_count"] = X.isna().sum(axis=1)
    X["missing_fraction"] = X.isna().mean(axis=1)

    return X