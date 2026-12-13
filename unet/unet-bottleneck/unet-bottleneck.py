import torch

def unet_bottleneck(x: torch.Tensor, kernel1: torch.Tensor, bias1: torch.Tensor,
                    kernel2: torch.Tensor, bias2: torch.Tensor) -> torch.Tensor:
    """
    Returns the bottleneck features with shape (B, H, W, C_out) and the dtype of x.
    """
    k1, k2, C_in, C_out = kernel1.shape
    k12, k2, C_in, C_out = kernel2.shape
    x = x.permute(0, 3, 1, 2)
    kernel1 = kernel1.permute(3, 2, 0, 1)
    kernel2 = kernel2.permute(3, 2, 0, 1)
    
    K1 = torch.nn.functional.conv2d(x, kernel1, bias1, padding=k1 // 2)
    Z = torch.relu(K1)
    return torch.relu(torch.nn.functional.conv2d(Z, kernel2, bias2, padding=k2 // 2)).permute(0, 2, 3, 1)