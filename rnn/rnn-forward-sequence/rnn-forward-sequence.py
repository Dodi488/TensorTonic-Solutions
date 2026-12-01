import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    B, T, D = X.shape
    h_prev = h_0
    hidden_state = []
    for i in range(T):
        x_t = X[:, i, :]
        h_t = torch.tanh(x_t @ W_xh.T + h_prev @ W_hh.T + b_h)
        hidden_state.append(h_t)
        h_prev = h_t

    final_hidden_state = hidden_state[-1]
    hidden_states = torch.stack(hidden_state, dim=1)
    return {"hidden_states": hidden_states, "final_hidden_state": final_hidden_state}