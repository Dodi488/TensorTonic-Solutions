import torch
import torch.nn.functional as F

def unet_encoder_block(x: torch.Tensor, kernel1: torch.Tensor, bias1: torch.Tensor,
                       kernel2: torch.Tensor, bias2: torch.Tensor) -> dict:
    """
    Returns pooled with shape (B, H // 2, W // 2, C2) and skip with shape (B, H, W, C2) in a dictionary, both with the dtype of x.
    """
    k1, k2, C_in, C_out = kernel2.shape
    
    x = x.permute(0, 3, 1, 2)
    kernel1 = kernel1.permute(3, 2, 0, 1)
    kernel2 = kernel2.permute(3, 2, 0, 1)

    K1 = F.conv2d(x, kernel1, bias1, padding=k1 // 2)
    RELU1 = torch.relu(K1)

    K2 = F.conv2d(RELU1, kernel2, bias2, padding=k1 // 2)
    S = torch.relu(K2)

    pooled = F.max_pool2d(S, kernel_size=2).permute(0, 2, 3, 1)
    return {"pooled": pooled, "skip": S.permute(0, 2, 3, 1)}