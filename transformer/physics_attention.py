import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


def make_heads(qkv, n_heads):
    shp = (qkv.size(0), qkv.size(1), n_heads, -1)
    return qkv.reshape(*shp).transpose(1, 2)


class PhysicsBiasedAttention(nn.Module):
    def forward(self, q, k, v, mask=None, attn_bias=None):
        score = th.matmul(q, k.transpose(2, 3)) / np.sqrt(q.size(-1))

        if attn_bias is not None:
            if attn_bias.dim() == 3:
                attn_bias = attn_bias[:, None, :, :]
            score = score + attn_bias.expand_as(score)

        if mask is not None:
            if mask.dim() == 3:
                mask = mask[:, None, :, :]
            score = score + mask.expand_as(score)

        shp = [q.size(0), q.size(-2), q.size(1) * q.size(-1)]
        attn = th.matmul(F.softmax(score, dim=3), v).transpose(1, 2)
        return attn.reshape(*shp)
