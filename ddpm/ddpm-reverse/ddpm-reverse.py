import torch

def reverse_step(x_t: torch.Tensor, t: int, epsilon_pred: torch.Tensor, betas: torch.Tensor, z: torch.Tensor = None) -> torch.Tensor:
    """
    Returns x at timestep t - 1 with the shape and dtype of x_t.
    """
    alpha_t = 1 - betas[t - 1]
    alpha_line = torch.cumprod(1 - betas, dim=0)[t - 1]
    mu_t = (1 / torch.sqrt(alpha_t)) * (x_t - (betas[t - 1] / torch.sqrt(1 - alpha_line)) * epsilon_pred)
    if t > 1:
        return mu_t + torch.sqrt(betas[t - 1]) * z
    return mu_t