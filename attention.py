import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.last_attn_weights = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor = None,
        value: torch.Tensor = None,
        mask: torch.Tensor = None,
        return_attn: bool = False,
    ):
        if key is None:
            key = query
        if value is None:
            value = key

        B, n_q, _ = query.shape
        n_k = key.size(1)

        q = self.q_proj(query).view(B, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, n_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)

        if mask is not None:
            if mask.dim() == 2:
                mask = mask.unsqueeze(1).unsqueeze(2)
            elif mask.dim() == 3:
                mask = mask.unsqueeze(1)
            scores = scores.masked_fill(~mask.bool(), float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        self.last_attn_weights = attn_weights.detach()

        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, n_q, self.d_model)
        output = self.out_proj(attn_output)
        output = self.dropout(output)

        if return_attn:
            return output, attn_weights
        return output