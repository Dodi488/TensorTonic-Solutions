import torch
import torch.nn.functional as F

def vgg_forward(x: torch.Tensor, config: list, kernels: list,
                biases: list, classifier: dict) -> torch.Tensor:
    """
    Returns raw class logits with shape (B, C_classes) and the dtype of x.
    """
    A_prev = x.permute(0, 3, 1, 2)
    l = 0
    for i, j in enumerate(config):
        if j == "M":
            A_prev = F.max_pool2d(A_prev, kernel_size=2, stride=2)
        else:
            A_prev = torch.relu(F.conv2d(A_prev, kernels[l].permute(3, 2, 0, 1), biases[l], padding=kernels[l].shape[0] // 2))
            l += 1

    new = A_prev.permute(0, 2, 3, 1).reshape(A_prev.shape[0], -1)
    h = torch.relu(new @ classifier["W1"] + classifier["b1"])
    h = torch.relu(h @ classifier["W2"] + classifier["b2"])
    return h @ classifier["W3"] + classifier["b3"]