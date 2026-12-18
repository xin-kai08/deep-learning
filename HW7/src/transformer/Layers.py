"""A Transformer decoder layer with self-attention and cross-attention."""

import torch.nn as nn

from ..config import DROPOUT

from .SubLayers import MultiHeadCrossAttention, MultiHeadSelfAttention, PositionwiseFeedForward


# ============================================================================
# Transformer Decoder Layer
# ============================================================================
class DecoderLayer(nn.Module):
    """Causal self-attention -> encoder cross-attention -> feed-forward network."""

    def __init__(self, d_model, d_inner, n_head, dropout=DROPOUT):
        super().__init__()
        self.slf_attn = MultiHeadSelfAttention(n_head, d_model, dropout)
        self.enc_attn = MultiHeadCrossAttention(n_head, d_model, dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout)

    def forward(self, x, encoder_output, self_mask, cross_mask):
        """Update target features using target history and valid source positions."""
        ########################################################################
        # TODO 4: Apply self-attention, encoder-decoder attention, and feed-forward.
        ########################################################################
        # 1. 摘要內部做self-attention
        x = self.slf_attn(x, self_mask)

        # 2. 用更新後的摘要表示，關注encoder的文章表示
        x = self.enc_attn(x, encoder_output, cross_mask)

        # 3. 經過feed-forward network
        x = self.pos_ffn(x)

        return x
        ########################################################################
        # End of your code
        ########################################################################
