import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,
                W_hh: torch.Tensor, b_h: torch.Tensor) -> dict:
    """
    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.
    """
    hidden = h_0
    states = []
    for step in range(X.shape[1]):
        hidden = torch.tanh(X[:, step, :] @ W_xh.T + hidden @ W_hh.T + b_h)
        states.append(hidden)
    return {"hidden_states": torch.stack(states, dim=1), "final_hidden_state": hidden}