import torch

def sgns_sgd_step(W_in: torch.Tensor, W_out: torch.Tensor,
                  center_id: int, pos_id: int,
                  neg_ids: torch.Tensor, lr: float) -> dict:
    """
    Returns updated W_in and W_out float64 tensors in a dictionary.
    """
    final_W_in = W_in.clone()
    final_W_out = W_out.clone()
    center = W_in[center_id].clone()
    final_snapshot = W_out.clone()

    v_o = torch.sigmoid(torch.dot(center, final_snapshot[pos_id])) - 1.0
    v_i = v_o * final_snapshot[pos_id]
    og = {pos_id: v_o * center}

    for i in neg_ids.tolist():
        coe = torch.sigmoid(torch.dot(center, final_snapshot[i]))
        v_i += coe * final_snapshot[i]
        og[i] = og.get(i, torch.zeros_like(center)) + coe * center

    final_W_in[center_id] -= lr * v_i
    for j, k in og.items():
        final_W_out[j] -= lr * k
    return {"W_in": final_W_in, "W_out": final_W_out}