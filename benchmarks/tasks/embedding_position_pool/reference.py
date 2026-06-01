import torch


def reference(table, token_ids, position, pool_mask, params):
    values = table[token_ids].float()
    if bool(params["operation"]["position_embedding"]):
        values = values + position.float().unsqueeze(0)
    mask = pool_mask.unsqueeze(-1).to(values.dtype)
    denom = mask.sum(dim=1).clamp_min(1.0)
    return (values * mask).sum(dim=1).div(denom).to(table.dtype)
