import numpy as np

def stratified_split(X: list, y: list, test_size: float = 0.2, seed: int = 42) -> dict:
    """
    Returns a dictionary with X_train, X_test, y_train, and y_test.
    """
    # Write code here
    X = np.array(X)
    y = np.array(y)
    rng = np.random.default_rng(seed)
    train_idx = []
    test_idx = []
    for i in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == i))
        counts = int(round(idx.size * test_size))
        if idx.size > 1:
            counts = min(counts, idx.size - 1)
        test_idx.extend(idx[:counts])
        train_idx.extend(idx[counts:])
    train_idx = np.sort(np.array(train_idx))
    test_idx = np.sort(np.array(test_idx))
    return {"X_train": X[train_idx], "X_test": X[test_idx], "y_train": y[train_idx], "y_test": y[test_idx]}