import torch
import torch.nn as nn
from embeddings import TransformerEmbedding
from attention import MultiHeadAttention
from feedforward import FeedForward


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, intermediate_size: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, intermediate_size, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        attn_out = self.self_attn(x, mask=mask)
        x = self.norm1(x + attn_out)
        ffn_out = self.ffn(x)
        x = self.norm2(x + ffn_out)
        return x


class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        num_layers: int = 3,
        intermediate_size: int = 128,
        max_seq_len: int = 32,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embedding = TransformerEmbedding(vocab_size, d_model, max_seq_len)
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, intermediate_size, dropout)
            for _ in range(num_layers)
        ])

    def forward(self, token_ids: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x, mask)
        return x