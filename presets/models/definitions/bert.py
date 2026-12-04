"""
BERT model implementation for DSE Framework.
Contains BERT encoder block definition.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812 - PyTorch convention


class BERTEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim), nn.ReLU(), nn.Linear(ff_dim, embed_dim)
        )
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual_1 = x
        attn_output = self.attention_block(x)
        x_after_attn = self.norm1(residual_1 + attn_output)
        residual_2 = x_after_attn
        ff_output = self.ff(x_after_attn)
        final_output = self.norm2(residual_2 + ff_output)
        return final_output

    def attention_block(self, x):
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        return self.out_proj(context)


class BERT(nn.Module):
    """Full BERT model with multiple encoder blocks"""

    def __init__(
        self,
        vocab_size=30522,
        embed_dim=768,
        num_heads=12,
        ff_dim=3072,
        num_layers=12,
        max_seq_len=512,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.positional_embedding = nn.Embedding(max_seq_len, embed_dim)
        self.encoder_blocks = nn.ModuleList(
            [BERTEncoderBlock(embed_dim, num_heads, ff_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, input_ids):
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)

        x = self.embedding(input_ids)
        x = x + self.positional_embedding(position_ids)

        for encoder in self.encoder_blocks:
            x = encoder(x)

        x = self.final_norm(x)
        return x
