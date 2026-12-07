import torch

def relu(x: torch.Tensor) -> torch.Tensor:
    """
    Returns the elementwise ReLU of x as a tensor with the shape and dtype of x.
    """
    return x.clamp_min(0)