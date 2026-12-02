import torch

def vgg_conv_block(x: torch.Tensor, kernels: list,
                   biases: list) -> torch.Tensor:
    """
    Returns the block activations with shape (B, H, W, C_out) and the dtype of x.
    """
    A_prev = x.permute(0, 3, 1, 2)
    Al = []
    for l in range(len(biases)):
        A_prev = torch.relu(torch.nn.functional.conv2d(A_prev, kernels[l].permute(3, 2, 0, 1), biases[l], padding=kernels[l].shape[0] // 2))
        Al.append(A_prev)
    return A_prev.permute(0, 2, 3, 1)