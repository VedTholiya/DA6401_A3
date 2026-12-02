import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..dataset import PAD_IDX, SOS_IDX, EOS_IDX


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017)."""
    def __init__(self, d_model, max_len=256, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x, offset=0):
        seq_len = x.size(1)
        x = x + self.pe[:, offset:offset + seq_len, :].to(x.dtype)
        return self.dropout(x)


class RotaryPositionalEmbedding(nn.Module):
    """Rotary Positional Embedding (RoPE, Su et al., 2021)."""
    def __init__(self, head_dim, max_len=256, base=10000.0):
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires an even head_dim"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_len, dtype=torch.float)
        freqs = torch.outer(t, inv_freq)  # [max_len, head_dim // 2]
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_len, head_dim]
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :])  # [1, 1, max_len, head_dim]
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :])

    @staticmethod
    def _rotate_half(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([-x2, x1], dim=-1)

    def forward(self, q, k, offset=0):
        # q, k: [B, H, T, D]
        seq_len_q = q.size(2)
        seq_len_k = k.size(2)
        cos_q = self.cos_cached[:, :, offset:offset + seq_len_q, :].to(q.dtype)
        sin_q = self.sin_cached[:, :, offset:offset + seq_len_q, :].to(q.dtype)
        cos_k = self.cos_cached[:, :, offset:offset + seq_len_k, :].to(k.dtype)
        sin_k = self.sin_cached[:, :, offset:offset + seq_len_k, :].to(k.dtype)
        q_rot = (q * cos_q) + (self._rotate_half(q) * sin_q)
        k_rot = (k * cos_k) + (self._rotate_half(k) * sin_k)
        return q_rot, k_rot


class MultiHeadAttention(nn.Module):
    """
    From-scratch Multi-Head Attention supporting:
    - Bidirectional self-attention (Encoder)
    - Causal self-attention with optional KV-cache (Decoder)
    - Cross-attention with precomputed K/V cache & attention weight export
    - Optional RoPE for self-attention
    """
    def __init__(self, d_model, num_heads, dropout=0.1, use_rope=False, max_len=256):
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) must be divisible by num_heads ({num_heads})"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim, max_len=max_len) if use_rope else None

    def _shape(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, T, D]

    def forward(
        self,
        query,
        key_value=None,
        key_padding_mask=None,
        is_causal=False,
        kv_cache=None,
        is_cross_attn=False,
        return_weights=False,
    ):
        """
        query: [B, Tq, d_model]
        key_value: [B, Tk, d_model] (if None, self-attention using query)
        key_padding_mask: [B, Tk] boolean mask where True = valid token, False = PAD
        kv_cache: optional dict {'k': Tensor, 'v': Tensor}
        Returns: (out [B, Tq, d_model], attn_weights [B, Tq, Tk] or None, updated_cache)
        """
        B, Tq, _ = query.shape
        q = self._shape(self.q_proj(query))

        if is_cross_attn:
            if kv_cache is not None and "k" in kv_cache:
                k, v = kv_cache["k"], kv_cache["v"]
                new_cache = kv_cache
            else:
                kv_src = key_value
                k = self._shape(self.k_proj(kv_src))
                v = self._shape(self.v_proj(kv_src))
                new_cache = {"k": k, "v": v}
        else:
            kv_src = query if key_value is None else key_value
            k_new = self._shape(self.k_proj(kv_src))
            v_new = self._shape(self.v_proj(kv_src))

            offset = kv_cache["k"].size(2) if (kv_cache is not None and "k" in kv_cache) else 0
            if self.rope is not None:
                q, k_new = self.rope(q, k_new, offset=offset)

            if kv_cache is not None and "k" in kv_cache:
                k = torch.cat([kv_cache["k"], k_new], dim=2)
                v = torch.cat([kv_cache["v"], v_new], dim=2)
            else:
                k, v = k_new, v_new
            new_cache = {"k": k, "v": v}

        Tk = k.size(2)
        # Attention scores computed in float32 for numerical stability under bf16/fp16
        scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale  # [B, H, Tq, Tk]

        if key_padding_mask is not None:
            # key_padding_mask: [B, Tk], True = valid, False = PAD
            scores = scores.masked_fill(~key_padding_mask[:, None, None, :], -1e9)

        if is_causal and Tq > 1:
            # Causal mask allowing position i (at offset + i) to attend to <= offset + i
            past_len = Tk - Tq
            row_idx = torch.arange(Tq, device=query.device).unsqueeze(1) + past_len
            col_idx = torch.arange(Tk, device=query.device).unsqueeze(0)
            causal_mask = col_idx > row_idx  # True where future (blocked)
            scores = scores.masked_fill(causal_mask[None, None, :, :], -1e9)

        attn_probs = F.softmax(scores, dim=-1).to(v.dtype)
        attn_probs_drop = self.attn_dropout(attn_probs)

        context = torch.matmul(attn_probs_drop, v)  # [B, H, Tq, D]
        context = context.transpose(1, 2).contiguous().view(B, Tq, self.d_model)
        out = self.out_proj(context)

        avg_weights = attn_probs.mean(dim=1) if return_weights else None  # [B, Tq, Tk]
        return out, avg_weights, new_cache


class SwiGLUFeedForward(nn.Module):
    """Modern SwiGLU Feed-Forward Network (Shazeer, 2020; Llama/PaLM style)."""
    def __init__(self, d_model, d_ff=None, dropout=0.1):
        super().__init__()
        if d_ff is None:
            # Keep param count comparable to standard 4*d_model FFN: (8/3)*d_model rounded to multiple of 32
            d_ff = int(round((8 * d_model / 3) / 32) * 32)
            d_ff = max(d_ff, 64)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.w_down(self.dropout(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, use_rope=False, max_len=256):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=use_rope, max_len=max_len)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, d_ff=d_ff, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask=None):
        attn_out, _, _ = self.self_attn(self.norm1(x), key_padding_mask=src_mask, is_causal=False)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class TransformerDecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff=None, dropout=0.1, use_rope=False, max_len=256):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=use_rope, max_len=max_len)
        self.norm2 = RMSNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout=dropout, use_rope=False, max_len=max_len)
        self.norm3 = RMSNorm(d_model)
        self.ffn = SwiGLUFeedForward(d_model, d_ff=d_ff, dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        enc_outputs,
        src_mask=None,
        tgt_mask=None,
        layer_cache=None,
        return_cross_attn=False,
    ):
        self_cache = layer_cache["self"] if layer_cache is not None else None
        cross_cache = layer_cache["cross"] if layer_cache is not None else None

        sa_out, _, new_self_cache = self.self_attn(
            self.norm1(x),
            key_padding_mask=tgt_mask,
            is_causal=True,
            kv_cache=self_cache,
            is_cross_attn=False,
        )
        x = x + self.dropout(sa_out)

        ca_out, cross_weights, new_cross_cache = self.cross_attn(
            self.norm2(x),
            key_value=enc_outputs,
            key_padding_mask=src_mask,
            is_causal=False,
            kv_cache=cross_cache,
            is_cross_attn=True,
            return_weights=return_cross_attn,
        )
        x = x + self.dropout(ca_out)
        x = x + self.dropout(self.ffn(self.norm3(x)))

        new_cache = {"self": new_self_cache, "cross": new_cross_cache}
        return x, cross_weights, new_cache


class TransformerSeq2Seq(nn.Module):
    """
    From-scratch Encoder-Decoder Transformer with Pre-LN RMSNorm, SwiGLU FFN,
    optional RoPE self-attention, KV-cached autoregressive decoding, and
    cross-attention weight export for alignment heatmaps.
    """
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=256,
        num_heads=4,
        enc_layers=3,
        dec_layers=3,
        d_ff=None,
        dropout=0.1,
        pos_encoding="sinusoidal",
        max_len=256,
        pad_idx=PAD_IDX,
    ):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.enc_layers_count = enc_layers
        self.dec_layers_count = dec_layers
        self.pos_encoding_type = pos_encoding.lower()
        self.pad_idx = pad_idx
        self.use_attention = True  # Exposes cross-attention maps

        use_rope = self.pos_encoding_type == "rope"
        self.embed_scale = math.sqrt(d_model)

        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)

        # Even with RoPE in self-attention, light sinusoidal PE helps cross-attention alignment
        self.src_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)
        self.tgt_pos = SinusoidalPositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.encoder_layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, num_heads, d_ff=d_ff, dropout=dropout, use_rope=use_rope, max_len=max_len)
            for _ in range(enc_layers)
        ])
        self.encoder_norm = RMSNorm(d_model)

        self.decoder_layers = nn.ModuleList([
            TransformerDecoderLayer(d_model, num_heads, d_ff=d_ff, dropout=dropout, use_rope=use_rope, max_len=max_len)
            for _ in range(dec_layers)
        ])
        self.decoder_norm = RMSNorm(d_model)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def create_mask(self, seq):
        return seq != self.pad_idx

    def encode(self, src):
        src_mask = self.create_mask(src)
        x = self.src_embedding(src) * self.embed_scale
        x = self.src_pos(x, offset=0)
        for layer in self.encoder_layers:
            x = layer(x, src_mask=src_mask)
        return self.encoder_norm(x), src_mask

    def forward(self, src, tgt, teacher_forcing_ratio=1.0):
        """
        Parallel teacher-forced Transformer forward pass.
        Returns outputs of shape [B, tgt_len, tgt_vocab_size] where outputs[:, 1:]
        aligns with tgt[:, 1:], matching Seq2SeqModel's interface.
        """
        B, tgt_len = tgt.shape
        enc_outputs, src_mask = self.encode(src)

        tgt_in = tgt[:, :-1]  # Predict tgt[:, 1:] from tgt[:, :-1]
        tgt_mask = self.create_mask(tgt_in)

        y = self.tgt_embedding(tgt_in) * self.embed_scale
        y = self.tgt_pos(y, offset=0)

        cross_weights = None
        for idx, layer in enumerate(self.decoder_layers):
            is_last = idx == len(self.decoder_layers) - 1
            y, cw, _ = layer(
                y,
                enc_outputs,
                src_mask=src_mask,
                tgt_mask=tgt_mask,
                layer_cache=None,
                return_cross_attn=is_last,
            )
            if is_last:
                cross_weights = cw

        logits = self.fc_out(self.decoder_norm(y))  # [B, tgt_len - 1, V]

        # Pad position 0 to preserve [B, tgt_len, V] convention
        outputs = torch.zeros(B, tgt_len, self.tgt_vocab_size, device=src.device, dtype=logits.dtype)
        outputs[:, 1:, :] = logits
        return outputs, cross_weights

    def init_decode_state(self, src):
        """Initializes encoder outputs and empty per-layer KV caches for fast decoding."""
        enc_outputs, src_mask = self.encode(src)
        return {
            "enc_outputs": enc_outputs,
            "src_mask": src_mask,
            "layer_caches": [None] * len(self.decoder_layers),
            "step": 0,
        }

    def decode_step(self, token_input, state):
        """
        Single autoregressive decoding step with KV-cache.
        token_input: [B] tensor of current token IDs
        Returns: (logits [B, V], new_state, attn_weights [B, src_len])
        """
        step = state["step"]
        y = self.tgt_embedding(token_input.unsqueeze(1)) * self.embed_scale  # [B, 1, d_model]
        y = self.tgt_pos(y, offset=step)

        new_caches = []
        cross_weights = None
        for idx, layer in enumerate(self.decoder_layers):
            is_last = idx == len(self.decoder_layers) - 1
            y, cw, layer_cache = layer(
                y,
                state["enc_outputs"],
                src_mask=state["src_mask"],
                tgt_mask=None,
                layer_cache=state["layer_caches"][idx],
                return_cross_attn=is_last,
            )
            new_caches.append(layer_cache)
            if is_last:
                cross_weights = cw.squeeze(1)  # [B, src_len]

        logits = self.fc_out(self.decoder_norm(y)).squeeze(1)  # [B, V]
        new_state = {
            "enc_outputs": state["enc_outputs"],
            "src_mask": state["src_mask"],
            "layer_caches": new_caches,
            "step": step + 1,
        }
        return logits, new_state, cross_weights

    def decode_greedy(self, src, max_len=40):
        """Batched KV-cached greedy decoding with early stopping on <eos>."""
        self.eval()
        with torch.no_grad():
            B = src.size(0)
            state = self.init_decode_state(src)
            dec_input = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
            finished = torch.zeros(B, dtype=torch.bool, device=src.device)

            predicted_tokens = []
            all_attentions = []

            for _ in range(max_len):
                logits, state, attn_weights = self.decode_step(dec_input, state)
                top1 = logits.argmax(dim=-1)
                top1 = torch.where(finished, torch.full_like(top1, EOS_IDX), top1)
                predicted_tokens.append(top1.unsqueeze(1))
                all_attentions.append(attn_weights.unsqueeze(1))

                finished = finished | (top1 == EOS_IDX)
                dec_input = top1
                if finished.all():
                    break

            predictions = torch.cat(predicted_tokens, dim=1)
            attentions = torch.cat(all_attentions, dim=1)
            return predictions, attentions
