"""
Qwen-family decoder block for the DSE Framework.

Captures the three architectural deltas vs. the BERT/GPT-2 block that actually
change the DSE problem:

  1. Grouped-Query Attention  - k_proj/v_proj emit ``num_kv_heads * head_dim``
     instead of the full width, shrinking the K/V tensors by ``H/H_kv``.
  2. SwiGLU feed-forward      - three matrices (gate, up, down) instead of two.
  3. Decoupled ``head_dim``   - ``num_heads * head_dim`` need not equal
     ``embed_dim`` (e.g. Qwen3-0.6B: 16 * 128 = 2048 vs embed_dim 1024).

Norm placement is kept identical to ``bert.py`` (post-norm, nn.LayerNorm) on
purpose: norm nodes are filtered out of the graph in stage 2, so mirroring the
BERT block keeps the graphs structurally comparable and isolates the three
deltas above as the only differences.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812 - PyTorch convention


class QwenDecoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads, head_dim, ff_dim):
        super().__init__()
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.n_rep = num_heads // num_kv_heads
        assert self.n_rep * num_kv_heads == num_heads

        q_dim = num_heads * head_dim
        kv_dim = num_kv_heads * head_dim

        self.q_proj = nn.Linear(embed_dim, q_dim)
        self.k_proj = nn.Linear(embed_dim, kv_dim)
        self.v_proj = nn.Linear(embed_dim, kv_dim)
        self.out_proj = nn.Linear(q_dim, embed_dim)

        # SwiGLU: down(silu(gate(x)) * up(x))
        self.gate_proj = nn.Linear(embed_dim, ff_dim)
        self.up_proj = nn.Linear(embed_dim, ff_dim)
        self.down_proj = nn.Linear(ff_dim, embed_dim)

        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        residual_1 = x
        attn_output = self.attention_block(x)
        x_after_attn = self.norm1(residual_1 + attn_output)
        residual_2 = x_after_attn
        ff_output = self.down_proj(
            F.silu(self.gate_proj(x_after_attn)) * self.up_proj(x_after_attn)
        )
        final_output = self.norm2(residual_2 + ff_output)
        return final_output

    def attention_block(self, x):
        """Grouped-Query Attention without materialising the KV replication.

        The n_rep query heads that share a KV head are stacked along the
        sequence axis instead of expanding K/V, so K and V stay at the GQA
        width [B, H_kv, S, hd].  Materialising the expansion (e.g. via
        repeat_interleave) would inflate K/V to the full [B, H, S, hd] and
        erase exactly the traffic saving this experiment is meant to measure.
        Numerically identical to the expanded form; uses only reshape /
        transpose / matmul, which the FX converter supports.
        """
        batch_size, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # [B, S, H*hd] -> [B, H_kv, n_rep*S, hd]
        q = q.view(
            batch_size, seq_len, self.num_kv_heads, self.n_rep, self.head_dim
        ).permute(0, 2, 3, 1, 4).reshape(
            # -1 (not n_rep*seq_len): seq_len is an FX proxy, so the arithmetic
            # would be traced as a stray compute node with no einsum equation.
            batch_size, self.num_kv_heads, -1, self.head_dim
        )
        # K/V keep the GQA width: [B, H_kv, S, hd]
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.matmul(attn_weights, v)

        # [B, H_kv, n_rep*S, hd] -> [B, S, H*hd]
        context = context.view(
            batch_size, self.num_kv_heads, self.n_rep, seq_len, self.head_dim
        ).permute(0, 3, 1, 2, 4).reshape(batch_size, seq_len, -1)
        return self.out_proj(context)
