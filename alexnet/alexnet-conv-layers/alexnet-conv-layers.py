import torch

def alexnet_conv1(image: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor,
                  stride: int, padding: int) -> torch.Tensor:
    """
    Returns the NHWC convolution output with shape (B, H_out, W_out, C_out) and the dtype of image.
    """
    image = image.permute(0, 3, 1, 2)
    kernel = kernel.permute(3, 2, 0, 1)
    y = torch.nn.functional.conv2d(image, kernel, bias, stride=stride, padding=padding)
    return y.permute(0, 2, 3, 1)