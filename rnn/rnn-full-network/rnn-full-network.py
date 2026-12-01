import torch

def vanilla_rnn(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, W_hy: torch.Tensor, b_h: torch.Tensor,
                b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    h_prev = h_0
    states = []
    for i in range(X.shape[1]):
        h_prev = torch.tanh(X[:, i, :] @ W_xh.T + h_prev @ W_hh.T + b_h)
        states.append(h_prev)

    h_t = torch.stack(states, dim=1)
    outputs = h_t @ W_hy.T + b_y
    return {"outputs": outputs, "final_hidden_state": states[-1]}