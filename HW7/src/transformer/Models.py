"""A pretrained text encoder with a custom autoregressive Transformer decoder."""

from contextlib import nullcontext
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel, AutoTokenizer

from ..config import (
    DECODER_LAYERS,
    DECODER_FFN_DIM,
    DROPOUT,
    FREEZE_ENCODER,
    GRADIENT_CHECKPOINTING,
    MAX_SOURCE_LENGTH,
    MAX_TARGET_LENGTH,
    MODEL_NAME,
    NUM_HEADS,
    SAMPLING,
    TOP_K,
    TOP_P,
)
from .Layers import DecoderLayer


# ============================================================================
# Sinusoidal Positional Encoding
# ============================================================================
class PositionalEncoding(nn.Module):
    """Add fixed sine/cosine position features to target token embeddings."""

    def __init__(self, d_model, max_length):
        super().__init__()
        positions = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        frequencies = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        # Alternate sine and cosine channels; the buffer follows the model device.
        table = torch.zeros(max_length, d_model)
        table[:, 0::2] = torch.sin(positions * frequencies)
        table[:, 1::2] = torch.cos(positions * frequencies[: d_model // 2])
        self.register_buffer("table", table.unsqueeze(0), persistent=False)

    def forward(self, x, offset=0):
        if offset + x.size(1) > self.table.size(1):
            raise ValueError("Target exceeds the positional encoding limit")
        return x + self.table[:, offset:offset + x.size(1)].to(dtype=x.dtype)


# ============================================================================
# Transformer Decoder
# ============================================================================
class Decoder(nn.Module):
    """Combine target embeddings, positional encoding, and stacked decoder layers."""

    def __init__(
        self,
        vocab_size,
        d_model,
        n_layers,
        n_head,
        pad_id,
        max_length,
        dropout,
        d_inner=None,
    ):
        super().__init__()

        ########################################################################
        # TODO 5: Create token embeddings, positional encoding, decoder layers,
        # dropout, and a final layer norm. Width is configurable.
        ########################################################################
        # Token ID轉成向量；PAD對應的embedding不透過此層更新
        self.trg_word_emb = nn.Embedding(
            vocab_size,
            d_model,
            padding_idx=pad_id,
        )

        # 使用上面已定義的位置編碼
        self.position_enc = PositionalEncoding(d_model, max_length)

        # 建立n_layers個獨立的DecoderLayer
        self.layer_stack = nn.ModuleList([
            DecoderLayer(
                d_model=d_model,
                d_inner=d_inner if d_inner is not None else 2 * d_model,
                n_head=n_head,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])

        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        ########################################################################
        # End of your code
        ########################################################################

    def forward(self, input_ids, target_valid, encoder_output, source_valid):
        """Return (B, T, C) target features using causal and source-padding masks."""
        ########################################################################
        # TODO 6: Combine causal and padding masks, then run the decoder stack.
        # SDPA masks use True for permitted keys. Cross-attention is not causal.
        ########################################################################
        # 1. Token embedding → 位置編碼 → dropout
        x = self.trg_word_emb(input_ids)
        x = self.position_enc(x)
        x = self.dropout(x)

        # 2. 建立causal mask：允許關注自己和前面的位置
        target_length = input_ids.size(1)

        causal_mask = torch.ones(
            target_length,
            target_length,
            dtype=torch.bool,
            device=input_ids.device,
        ).tril()

        # 3. 結合causal mask與摘要的padding mask
        # 結果形狀：(batch, 1, target_length, target_length)
        self_mask = (
            causal_mask[None, None, :, :]
            & target_valid.bool()[:, None, None, :]
        )

        # 4. Cross-attention只遮住文章的PAD
        # 形狀：(batch, 1, 1, source_length)
        cross_mask = source_valid.bool()[:, None, None, :]

        # 5. 依序通過每一層decoder
        for layer in self.layer_stack:
            if self.training and getattr(self, "gradient_checkpointing", False):
                x = checkpoint(
                    layer,
                    x,
                    encoder_output,
                    self_mask,
                    cross_mask,
                    use_reentrant=False,
                )
            else:
                x = layer(x, encoder_output, self_mask, cross_mask)

        # 6. 最後做LayerNorm
        return self.layer_norm(x)
        ########################################################################
        # End of your code
        ########################################################################

    def prepare_cache(self, encoded):
        """Project source keys/values once for each decoder layer."""
        return [
            {"self": None, "cross": layer.enc_attn.project_source(encoded)}
            for layer in self.layer_stack
        ]

    def step(self, token, position, cache, source_valid):
        """Decode one position using cached target and source keys/values."""
        x = self.position_enc(self.trg_word_emb(token), offset=position)
        for layer, state in zip(self.layer_stack, cache):
            x, state["self"] = layer.slf_attn.step(x, state["self"])
            x = layer.enc_attn.step(x, state["cross"], source_valid[:, None, None, :])
            x = layer.pos_ffn(x)
        return self.layer_norm(x)


# ============================================================================
# Encoder-Decoder Summarization Model
# ============================================================================
class Seq2SeqModel(nn.Module):
    """Combine a pretrained text encoder with a trainable autoregressive decoder."""

    def __init__(
        self,
        model_name=MODEL_NAME,
        revision=None,
        decoder_layers=DECODER_LAYERS,
        n_head=NUM_HEADS,
        dropout=DROPOUT,
        freeze_encoder=FREEZE_ENCODER,
        max_target_length=MAX_TARGET_LENGTH,
        max_source_length=MAX_SOURCE_LENGTH,
        pretrained=True,
        encoder_config=None,
        tokenizer=None,
        decoder_ffn_dim=DECODER_FFN_DIM,
        generation_sampling=SAMPLING,
    ):
        super().__init__()
        self.model_name = model_name
        self.revision = revision
        self.freeze_encoder = freeze_encoder
        self.max_target_length = max_target_length
        self.max_source_length = max_source_length
        self.decoder_layers = decoder_layers
        self.n_head = n_head
        self.dropout = dropout
        self.generation_sampling = generation_sampling

        # Load the assigned pretrained encoder and its tokenizer.
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
        )
        if pretrained:
            self.encoder = AutoModel.from_pretrained(
                model_name,
                revision=revision,
                attn_implementation="sdpa",
            )
        else:
            if encoder_config is None:
                encoder_config = AutoConfig.from_pretrained(model_name, revision=revision)
            self.encoder = AutoModel.from_config(encoder_config, attn_implementation="sdpa")

        # BERT-style tokenizers use CLS/SEP in place of BOS/EOS.
        hidden_size = self.encoder.config.hidden_size
        self.decoder_ffn_dim = decoder_ffn_dim if decoder_ffn_dim is not None else 2 * hidden_size
        self.pad_id = self.tokenizer.pad_token_id
        self.bos_id = self.tokenizer.bos_token_id
        self.eos_id = self.tokenizer.eos_token_id
        if self.bos_id is None:
            self.bos_id = self.tokenizer.cls_token_id
        if self.eos_id is None:
            self.eos_id = self.tokenizer.sep_token_id
        if None in (self.pad_id, self.bos_id, self.eos_id):
            raise ValueError("The tokenizer must define PAD, BOS/CLS, and EOS/SEP tokens")

        self.decoder = Decoder(
            len(self.tokenizer),
            hidden_size,
            decoder_layers,
            n_head,
            self.pad_id,
            max_target_length,
            dropout,
            d_inner=self.decoder_ffn_dim,
        )
        self.decoder.gradient_checkpointing = GRADIENT_CHECKPOINTING
        self.output_projection = nn.Linear(hidden_size, len(self.tokenizer), bias=False)

        # Preserve baseline initialization: copy original pretrained embeddings
        # into independent decoder parameters; never load an earlier decoder.
        # Tie the decoder embedding and output projection to the same parameter.
        with torch.no_grad():
            self.decoder.trg_word_emb.weight.copy_(self.encoder.get_input_embeddings().weight)
        self.output_projection.weight = self.decoder.trg_word_emb.weight

        if freeze_encoder:
            self.encoder.requires_grad_(False)
            self.encoder.eval()
        elif GRADIENT_CHECKPOINTING:
            self.encoder.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def train(self, mode=True):
        """Keep a frozen encoder in eval mode while the decoder is training."""
        super().train(mode)
        if self.freeze_encoder:
            self.encoder.eval()
        return self

    def encode(self, input_ids, attention_mask):
        """Return (B, S, C) source features, enabling gradients only for encoder fine-tuning."""
        context = torch.no_grad() if self.freeze_encoder else nullcontext()
        with context:
            return self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            ).last_hidden_state

    def forward(self, input_ids, attention_mask, decoder_input_ids):
        """Return raw next-token logits with shape (B, T, vocabulary_size)."""
        encoded = self.encode(input_ids, attention_mask)
        decoded = self.decoder(
            decoder_input_ids,
            decoder_input_ids.ne(self.pad_id),
            encoded,
            attention_mask.bool(),
        )
        return self.output_projection(decoded)

    @staticmethod
    def top_k_top_p_filtering(logits, top_k=0, top_p=1.0):
        """Mask excluded candidates with -inf while keeping logits for valid candidates."""
        ########################################################################
        # TODO 8: Filter raw logits using top-k and nucleus (top-p) sampling.
        # Preserve at least one candidate per row and do not apply softmax to the return value.
        ########################################################################
        # 複製一份，避免修改原本的logits
        filtered_logits = logits.clone()

        # 1. Top-k：只保留分數最高的k個token
        if top_k > 0:
            k = min(top_k, filtered_logits.size(-1))

            top_indices = torch.topk(
                filtered_logits, k, dim=-1
            ).indices

            keep_mask = torch.zeros_like(
                filtered_logits, dtype=torch.bool
            )
            keep_mask.scatter_(-1, top_indices, True)

            filtered_logits = filtered_logits.masked_fill(
                ~keep_mask, float("-inf")
            )

        # 2. Top-p：保留累積機率達到p的候選
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(
                filtered_logits,
                descending=True,
                dim=-1,
            )

            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

            # 先標記累積機率超過p的位置
            sorted_remove = cumulative_probs > top_p

            # 右移一格，保留第一個跨過門檻的token
            sorted_remove[..., 1:] = sorted_remove[..., :-1].clone()

            # 至少保留最高分的token
            sorted_remove[..., 0] = False

            # 將排序後的遮罩放回原本的token順序
            remove_mask = torch.zeros_like(
                sorted_remove
            ).scatter(-1, sorted_indices, sorted_remove)

            filtered_logits = filtered_logits.masked_fill(
                remove_mask, float("-inf")
            )

        return filtered_logits
        ########################################################################
        # End of your code
        ########################################################################

    @torch.inference_mode()
    def generate(
        self,
        input_ids,
        attention_mask,
        max_new_tokens=None,
        sampling=None,
        top_k=TOP_K,
        top_p=TOP_P,
        use_cache=True,
    ):
        """Generate summaries using greedy decoding or top-k/top-p sampling."""
        if sampling is None:
            sampling = self.generation_sampling
        if self.training:
            raise RuntimeError("Call model.eval() before generation")
        if max_new_tokens is None:
            limit = self.max_target_length - 1
        else:
            limit = max_new_tokens
        if not 1 <= limit < self.max_target_length:
            raise ValueError("Generation length must fit the decoder positional limit")

        # Encode each source once; reuse its features at every decoding step.
        encoded = self.encode(input_ids, attention_mask)
        tokens = input_ids.new_full((input_ids.size(0), 1), self.bos_id)
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        cache = self.decoder.prepare_cache(encoded) if use_cache else None

        ########################################################################
        # TODO 9: Decode one token at a time, using cached encoder outputs.
        # Support greedy decoding and sampling; append PAD after a sequence finishes.
        # Stop when all sequences produce EOS or the generation limit is reached.
        ########################################################################
        for position in range(limit):
            # 1. 取得decoder輸出
            if use_cache:
                # 只處理最新的一個token，前面的資訊已存在cache
                decoded = self.decoder.step(
                    token=tokens[:, -1:],
                    position=position,
                    cache=cache,
                    source_valid=attention_mask.bool(),
                )
            else:
                # 不使用cache，每次重新處理整段已生成的摘要
                decoded = self.decoder(
                    input_ids=tokens,
                    target_valid=tokens.ne(self.pad_id),
                    encoder_output=encoded,
                    source_valid=attention_mask.bool(),
                )

            # 2. 只取最後一個位置，預測下一個token
            logits = self.output_projection(decoded[:, -1, :])

            # 3. 抽樣，或直接選最高分
            if sampling:
                filtered_logits = self.top_k_top_p_filtering(
                    logits,
                    top_k=top_k,
                    top_p=top_p,
                )
                probs = torch.softmax(filtered_logits, dim=-1)
                next_token = torch.multinomial(
                    probs, num_samples=1
                ).squeeze(-1)
            else:
                next_token = logits.argmax(dim=-1)

            # 4. 已完成的摘要只接上PAD
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_id),
                next_token,
            )

            # 5. 將新token接到摘要後面
            tokens = torch.cat(
                [tokens, next_token.unsqueeze(1)],
                dim=1,
            )

            # 6. 更新完成狀態
            finished = finished | next_token.eq(self.eos_id)

            # 7. 所有摘要都完成，就提早結束
            if finished.all():
                break
        ########################################################################
        # End of your code
        ########################################################################
        return self.tokenizer.batch_decode(tokens, skip_special_tokens=True)

    def model_config(self):
        """Store the architecture and tokenizer settings needed to reload a checkpoint."""
        return {
            "model_name": self.model_name,
            "revision": self.revision,
            "decoder_layers": self.decoder_layers,
            "decoder_ffn_dim": self.decoder_ffn_dim,
            "generation_sampling": self.generation_sampling,
            "n_head": self.n_head,
            "dropout": self.dropout,
            "freeze_encoder": self.freeze_encoder,
            "max_target_length": self.max_target_length,
            "max_source_length": self.max_source_length,
            "encoder_config": self.encoder.config.to_dict(),
        }
