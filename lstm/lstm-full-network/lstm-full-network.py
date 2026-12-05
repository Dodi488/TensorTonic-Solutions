import torch

def lstm_forward(X: torch.Tensor, W_f: torch.Tensor, W_i: torch.Tensor,
                 W_c: torch.Tensor, W_o: torch.Tensor, b_f: torch.Tensor,
                 b_i: torch.Tensor, b_c: torch.Tensor, b_o: torch.Tensor,
                 W_y: torch.Tensor, b_y: torch.Tensor) -> dict:
    """
    Returns a dictionary with outputs of shape (N, T, O), final_hidden_state of shape (N, H) and final_cell_state of shape (N, H), all with the dtype of X.
    """
    N, T, D = X.shape
    h = torch.zeros((N, b_f.shape[0]), dtype=X.dtype)
    C = torch.zeros_like(h)
    outputs = []
    for i in range(T):
        joined = torch.concatenate([h, X[:, i, :]], dim=-1)
        f_t = torch.sigmoid(joined @ W_f.T + b_f)
        i_t = torch.sigmoid(joined @ W_i.T + b_i)
        C_tilde_t = torch.tanh(joined @ W_c.T + b_c)
        C = f_t * C + i_t * C_tilde_t
        o_t = torch.sigmoid(joined @ W_o.T + b_o)
        h = o_t * torch.tanh(C)
        outputs.append(h @ W_y.T + b_y)
    return {"outputs":torch.stack(outputs, dim=1),"final_hidden_state":h,"final_cell_state":C}