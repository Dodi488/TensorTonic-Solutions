import torch

class GRU:
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.hidden_dim = hidden_dim
        scale = (2.0 / (input_dim + hidden_dim)) ** 0.5
        self.W_r = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.W_z = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.W_h = torch.randn(hidden_dim, hidden_dim + input_dim) * scale
        self.b_r = torch.zeros(hidden_dim)
        self.b_z = torch.zeros(hidden_dim)
        self.b_h = torch.zeros(hidden_dim)
        self.W_y = torch.randn(output_dim, hidden_dim) * (2.0 / (hidden_dim + output_dim)) ** 0.5
        self.b_y = torch.zeros(output_dim)

    def forward(self, X: torch.Tensor) -> dict:
        """
        Returns a dictionary with outputs of shape (N, T, O) and final_hidden_state of shape (N, H), both with the dtype of X.
        """
        N, T, D = X.shape
        h = torch.zeros((N, self.hidden_dim), dtype=X.dtype)
        C = torch.zeros_like(h)
        output = []
        for i in range(T):
            joined = torch.concatenate([h, X[:, i, :]], dim=-1)
            r_t = torch.sigmoid(joined @ self.W_r.T + self.b_r)
            z_t = torch.sigmoid(joined @ self.W_z.T + self.b_z)
            h_tilde_t = torch.tanh((torch.concatenate([r_t * h, X[:, i, :]], dim=-1)) @ self.W_h.T + self.b_h)
            h = z_t * h + (1 - z_t) * h_tilde_t
            output.append(h @ self.W_y.T + self.b_y)

        return {"outputs": torch.stack(output, dim=1), "final_hidden_state": h}