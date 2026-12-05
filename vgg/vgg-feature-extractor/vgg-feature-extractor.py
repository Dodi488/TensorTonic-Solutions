import torch

def vgg_features(x: torch.Tensor, config: list,
                 kernels: list, biases: list) -> torch.Tensor:
    """
    Returns the VGG features in NHWC layout with the dtype of x.
    """
    A_tilde = x.permute(0, 3, 1, 2)
    l = 0
    for i, j in enumerate(config):
        if j == "M":
            A_tilde = torch.nn.functional.max_pool2d(A_tilde, kernel_size=2, stride=2)
        else:
            A_tilde = torch.relu(torch.nn.functional.conv2d(A_tilde, kernels[l].permute(3, 2, 0, 1), biases[l], padding=kernels[l].shape[0] // 2))
            l += 1

    return A_tilde.permute(0, 2, 3, 1)