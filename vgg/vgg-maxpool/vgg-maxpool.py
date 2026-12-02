import torch
import torch.nn.functional as F

def vgg_maxpool(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the pooled tensor with shape (B, H // 2, W // 2, C) in NHWC layout and the dtype of x.
    """
    Y = F.max_pool2d(x.permute(0, 3, 1, 2), kernel_size=2, stride=2)
    return Y.permute(0, 2, 3, 1)