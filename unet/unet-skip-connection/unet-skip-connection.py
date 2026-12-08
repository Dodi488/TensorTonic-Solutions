import torch

def crop_and_concat(encoder_features: torch.Tensor,
                    decoder_features: torch.Tensor) -> torch.Tensor:
    """
    Returns the centered encoder crop concatenated before the decoder features, with shape (B, H_d, W_d, C_e + C_d) and the dtype of encoder_features.
    """
    _, H_e, W_e, _ = encoder_features.shape
    _, H_d, W_d, _ = decoder_features.shape

    s_h = (H_e - H_d) // 2
    s_w = (W_e - W_d) // 2

    x_crop = encoder_features[:, s_h : s_h + H_d, s_w : s_w + W_d, :]
    return torch.concatenate([x_crop, decoder_features], dim=-1)