"""Self-attention, cross-attention, and position-wise feed-forward sublayers."""

import torch
import torch.nn as nn

from ..config import DROPOUT
import torch.nn.functional as F


# ============================================================================
# Multi-Head Self-Attention
# ============================================================================
class MultiHeadSelfAttention(nn.Module):
    """Attend to permitted target positions and return features of shape (B, T, C)."""

    def __init__(self, n_head, d_model, dropout=DROPOUT):
        super().__init__()
        if d_model % n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.d_qkv = d_model // n_head
        self.w_qkv = nn.Linear(d_model, 3 * d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout_rate = dropout
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x, allowed_mask):
        """Use a causal target mask that also excludes padding keys."""
        ########################################################################
        # TODO 2: Project Q/K/V, split heads, and apply PyTorch SDPA.
        # Inputs use (batch, length, hidden); SDPA uses (batch, heads, length, head_dim).
        # A True mask entry permits attention. Disable attention dropout in eval mode.
        # Finish with output projection, dropout, residual connection, and layer norm.
        ########################################################################
        # 1. 記錄輸入維度，保留原始x供residual connection使用
        batch, length, hidden = x.shape

        # 2. 一次投影出Q、K、V，並拆出head維度
        qkv = self.w_qkv(x).reshape(
            batch, length, 3, self.n_head, self.d_qkv
        )

        # 3. 調整維度，再分成Q、K、V
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        # 4. 計算attention；只有訓練時使用attention dropout
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed_mask,
            dropout_p=self.dropout_rate if self.training else 0.0,
        )

        # 5. 合併所有head
        output = output.transpose(1, 2).reshape(batch, length, hidden)

        # 6. 輸出投影、dropout、residual connection、LayerNorm
        output = self.w_o(output)
        output = self.dropout_layer(output)

        return self.layer_norm(x + output)
        ########################################################################
        # End of your code
        ########################################################################

    def step(self, x, cache=None):
        """Append one target position to the self-attention KV cache."""
        batch, length, hidden = x.shape
        qkv = self.w_qkv(x).reshape(batch, length, 3, self.n_head, self.d_qkv)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)

        # A single query may attend to every cached position: none are in the future.
        output = F.scaled_dot_product_attention(q, k, v)
        output = output.transpose(1, 2).reshape(batch, length, hidden)
        return self.layer_norm(x + self.w_o(output)), (k, v)


# ============================================================================
# Multi-Head Cross-Attention
# ============================================================================
class MultiHeadCrossAttention(nn.Module):
    """Use target queries and source keys/values when source and target lengths differ."""

    def __init__(self, n_head, d_model, dropout=DROPOUT):
        super().__init__()
        if d_model % n_head:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.d_qkv = d_model // n_head
        self.w_q = nn.Linear(d_model, d_model)
        self.w_kv = nn.Linear(d_model, 2 * d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout_rate = dropout
        self.dropout_layer = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x_q, x_kv, allowed_mask):
        """Mask padded source keys and return target features of shape (B, T, C)."""
        ########################################################################
        # TODO 3: Use decoder queries and encoder keys/values for cross-attention.
        # Source and target lengths may differ; mask padded source keys.
        # Merge heads, then apply output projection, dropout, residual, and layer norm.
        ########################################################################
        # 1. 分別取得摘要與文章的長度
        batch, target_length, hidden = x_q.shape
        source_length = x_kv.shape[1]

        # 2. 從decoder輸入產生Q，再拆成多個head
        q = self.w_q(x_q).reshape(
            batch, target_length, self.n_head, self.d_qkv
        )
        q = q.transpose(1, 2)

        # 3. 從encoder輸出產生K、V，再拆成多個head
        kv = self.w_kv(x_kv).reshape(
            batch, source_length, 2, self.n_head, self.d_qkv
        )
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

        # 4. 計算cross-attention，遮住文章的PAD位置
        output = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=allowed_mask,
            dropout_p=self.dropout_rate if self.training else 0.0,
        )

        # 5. 合併head，輸出長度跟Q相同
        output = output.transpose(1, 2).reshape(
            batch, target_length, hidden
        )

        # 6. 輸出投影、dropout、residual connection、LayerNorm
        output = self.w_o(output)
        output = self.dropout_layer(output)

        return self.layer_norm(x_q + output)
        ########################################################################
        # End of your code
        ########################################################################

    def project_source(self, encoded):
        """Cache the source projection independently of target positions."""
        batch, length, _ = encoded.shape
        kv = self.w_kv(encoded).reshape(batch, length, 2, self.n_head, self.d_qkv)
        return tuple(kv.permute(2, 0, 3, 1, 4).unbind(0))

    def step(self, x, source_cache, allowed_mask):
        """Apply cross-attention using already projected source keys and values."""
        batch, length, hidden = x.shape
        q = self.w_q(x).reshape(batch, length, self.n_head, self.d_qkv).transpose(1, 2)
        output = F.scaled_dot_product_attention(q, *source_cache, attn_mask=allowed_mask)
        output = output.transpose(1, 2).reshape(batch, length, hidden)
        return self.layer_norm(x + self.w_o(output))


# ============================================================================
# Position-Wise Feed-Forward Network
# ============================================================================
class PositionwiseFeedForward(nn.Module):
    """Linear -> ReLU -> Linear, followed by dropout, residual addition, and layer norm."""

    def __init__(self, d_model, d_inner, dropout=DROPOUT):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_inner)
        self.w_2 = nn.Linear(d_inner, d_model)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.layer_norm(x + self.dropout(self.w_2(F.relu(self.w_1(x)))))
