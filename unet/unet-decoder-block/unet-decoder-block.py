import torch

def unet_decoder_block(x: torch.Tensor, skip: torch.Tensor,
                       W_up: torch.Tensor, b_up: torch.Tensor,
                       kernel1: torch.Tensor, bias1: torch.Tensor,
                       kernel2: torch.Tensor, bias2: torch.Tensor) -> torch.Tensor:
    """
    Returns the decoder features in NHWC layout with shape (B, 2H, 2W, C_out) and the dtype of x.
    """
    x = x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    U = torch.relu(x @ W_up + b_up)

    H_u, W_u = U.shape[1], U.shape[2]
    h_s, w_s = skip.shape[1], skip.shape[2]
    top  = (h_s - H_u) // 2
    left = (w_s - W_u) // 2
    S_crop = skip[:, top:top+H_u, left:left+W_u, :]

    M = torch.concatenate([S_crop, U], dim=-1)
    K = kernel1.shape[0]
    pad = K // 2
    Z = M.permute(0, 3, 1, 2)
    Z = torch.nn.functional.conv2d(Z, kernel1.permute(3, 2, 0, 1), bias1, padding=pad)
    Z = torch.relu(Z)
    Z = Z.permute(0, 2, 3, 1)

    K = kernel2.shape[0]
    pad = K // 2
    Z = Z.permute(0, 3, 1, 2)
    Z = torch.nn.functional.conv2d(Z, kernel2.permute(3, 2, 0, 1), bias2, padding=pad)
    Z = torch.relu(Z)
    Z2 = Z.permute(0, 2, 3, 1)

    return Z2.to(x.dtype)