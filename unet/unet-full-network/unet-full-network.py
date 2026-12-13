import torch
import torch.nn.functional as F

def unet_forward(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """
    Returns raw per-pixel segmentation logits in NHWC layout with shape (B, H, W, K) and the dtype of x.
    """
    k1 = weights["enc_kernel1"].shape[0]
    k2 = weights["enc_kernel2"].shape[0]
    
    x = x.permute(0, 3, 1, 2)
    dec_kernel1 = weights["enc_kernel1"].permute(3, 2, 0, 1)
    dec_kernel2 = weights["enc_kernel2"].permute(3, 2, 0, 1)
    dec_bias1 = weights["enc_bias1"]
    dec_bias2 = weights["enc_bias2"]

    K1 = F.conv2d(x, dec_kernel1, dec_bias1, padding=k1 // 2)
    RELU1 = torch.relu(K1)

    K2 = F.conv2d(RELU1, dec_kernel2, dec_bias2, padding=k2 // 2)
    S = torch.relu(K2)

    P = F.max_pool2d(S, kernel_size=2)

    bridge_kernel1 = weights["bridge_kernel1"].permute(3, 2, 0, 1)
    k1 = bridge_kernel1.shape[2]
    bridge_kernel2 = weights["bridge_kernel2"].permute(3, 2, 0, 1)
    k2 = bridge_kernel2.shape[2]
    bridge_bias1 = weights["bridge_bias1"]
    bridge_bias2 = weights["bridge_bias2"]
    
    MC = torch.relu(F.conv2d(P, bridge_kernel1, bridge_bias1, padding=k1 // 2))
    M = torch.relu(F.conv2d(MC, bridge_kernel2, bridge_bias2, padding=k2 // 2)).permute(0, 2, 3, 1)
    M = M.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)
    U = torch.relu(M @ weights["W_up"] + weights["b_up"])

    enc_kernel1 = weights["dec_kernel1"].permute(3, 2, 0, 1)
    enc_kernel2 = weights["dec_kernel2"].permute(3, 2, 0, 1)
    enc_bias1 = weights["dec_bias1"]
    enc_bias2 = weights["dec_bias2"]

    S = S.permute(0, 2, 3, 1)
    H_u, W_u = U.shape[1], U.shape[2]
    h_s, w_s = S.shape[1], S.shape[2]
    top  = (h_s - H_u) // 2
    left = (w_s - W_u) // 2
    S_crop = S[:, top:top+H_u, left:left+W_u, :]

    M = torch.concatenate([S_crop, U], dim=-1)
    K = enc_kernel1.shape[2]
    pad = K // 2
    Z = M.permute(0, 3, 1, 2)
    Z = F.conv2d(Z, enc_kernel1, enc_bias1, padding=pad)
    Z = torch.relu(Z)
    Z = Z.permute(0, 2, 3, 1)

    K = enc_kernel2.shape[2]
    pad = K // 2
    Z = Z.permute(0, 3, 1, 2)
    Z = F.conv2d(Z, enc_kernel2, enc_bias2, padding=pad)
    Z = torch.relu(Z)
    Z2 = Z.permute(0, 2, 3, 1)

    return Z2 @ weights["W_out"] + weights["b_out"]