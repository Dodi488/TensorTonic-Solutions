import numpy as np

def gru_cell_forward(x: list, h_prev: list, params: dict) -> np.ndarray:
    """
    Returns the updated hidden state as a NumPy array matching the shape of h_prev.
    """
    # Write code here
    z = x @ params["Wz"] + h_prev @ params["Uz"] + params["bz"]
    z_t = 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    r = x @ params["Wr"] + h_prev @ params["Ur"] + params["br"]
    r_t = 1.0 / (1.0 + np.exp(-np.clip(r, -500, 500)))

    h_tilde_t = np.tanh(x @ params["Wh"] + (r_t * h_prev) @ params["Uh"] + params["bh"])

    return (1 - z_t) * h_prev + z_t * h_tilde_t