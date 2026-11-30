import torch

def bptt_single_step(dh_next: torch.Tensor, h_t: torch.Tensor,
                     h_prev: torch.Tensor, x_t: torch.Tensor,
                     W_hh: torch.Tensor, W_xh: torch.Tensor) -> dict:
    """
    Returns a dictionary with dh_prev, dx, dW_hh, dW_xh and db_h, all with the dtype of dh_next.
    """
    da_t = dh_next * (1 - torch.square(h_t))
    dh_prev = da_t @ W_hh
    dx = da_t @ W_xh
    dW_hh = da_t.T @ h_prev
    dW_xh = da_t.T @ x_t
    db_h = torch.sum(da_t, axis=0)
    return {"dh_prev": dh_prev, "dx": dx, "dW_hh": dW_hh, "dW_xh": dW_xh, "db_h": db_h}