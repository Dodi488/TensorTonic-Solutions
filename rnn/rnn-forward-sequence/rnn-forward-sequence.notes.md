import torch

def rnn_forward(X: torch.Tensor, h_0: torch.Tensor, W_xh: torch.Tensor,

                W_hh: torch.Tensor, b_h: torch.Tensor) -&gt; dict:

    """

    Returns a dictionary with hidden_states of shape (N, T, H) and final_hidden_state of shape (N, H), both with the dtype of X.

    """

    B, T, D = X.shape

    h_prev = h_0

    hidden_states = []

    for i in range(T):

        x_t = X[:, i, :]

        h_t = 

    

    return {"hidden_states": hidden_states, "final_hidden_state": final_hidden_state}