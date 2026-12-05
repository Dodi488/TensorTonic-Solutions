import torch

def ddpm_sample(x_T: torch.Tensor, betas: torch.Tensor, epsilon_preds: torch.Tensor, z_values: torch.Tensor) -> torch.Tensor:
    """
    Returns the final denoised sample x_0 with the shape and dtype of x_T.
    """
    x_0 = x_T
    alpha_line = torch.cumprod(1 - betas, dim=0)
    T = betas.shape[0]
    for i, t in enumerate(range(T, 0, -1)):
        alpha_t = 1 - betas[t - 1]
        alpha_line_t = alpha_line[t - 1]
        
        mu_t = ((x_0 - (betas[t - 1] / torch.sqrt(1 - alpha_line_t)) * epsilon_preds[i]) / torch.sqrt(alpha_t))

        if t > 1:
            x_0 = mu_t + torch.sqrt(betas[t - 1]) * z_values[i]
        else:
            x_0 = mu_t

    return x_0