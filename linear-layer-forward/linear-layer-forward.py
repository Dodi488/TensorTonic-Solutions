import numpy as np

def linear_layer_forward(X: list, W: list, b: list) -> list:
    """
    Returns the affine transformation for every input row.
    """
    # Write code here
    X = np.asarray(X, dtype=int)
    W = np.asarray(W, dtype=int)
    b = np.asarray(b, dtype=int)

    return (X @ W + b).tolist()