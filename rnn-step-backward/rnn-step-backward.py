import numpy as np

def rnn_step_backward(dh: list, cache: list) -> dict:
    """
    Returns a dictionary with dx_t, dh_prev, dW, dU, and db.
    """
    # Write code here
    x_t, h_prev, h_t, W, U, b = (np.asarray(x) for x in cache)

    dh = np.asarray(dh, dtype=float)
    dz_t = dh * (1 - np.square(h_t))

    dx_t = W.T @ dz_t
    dh_prev = U.T @ dz_t

    dW_xh = np.outer(dz_t, x_t)
    dW_hh = np.outer(dz_t, h_prev)
    db_h = dz_t
    
    return {"dx_t": dx_t, "dh_prev": dh_prev, "dW": dW_xh, "dU": dW_hh, "db": db_h}