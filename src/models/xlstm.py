import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .transformer import RMSNorm, MultiHeadAttention
from ..dataset import PAD_IDX, SOS_IDX, EOS_IDX


class CausalConv1d(nn.Module):
    """Depthwise causal 1D convolution used in xLSTM blocks (supports step-wise state)."""
    def __init__(self, channels, kernel_size=4):
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=kernel_size - 1,
            groups=channels,
        )

    def forward(self, x):
        # x: [B, T, C]
        T = x.size(1)
        out = self.conv(x.transpose(1, 2))[:, :, :T]
        return out.transpose(1, 2)

    def forward_step(self, x_step, conv_state=None):
        """
        x_step: [B, C]
        conv_state: [B, C, kernel_size - 1]
        Returns: (out [B, C], new_conv_state [B, C, kernel_size - 1])
        """
        B, C = x_step.shape
        if conv_state is None:
            conv_state = torch.zeros(B, C, self.kernel_size - 1, device=x_step.device, dtype=x_step.dtype)
        window = torch.cat([conv_state, x_step.unsqueeze(-1)], dim=-1)  # [B, C, K]
        # Depthwise conv weight: [C, 1, K]
        out = (window * self.conv.weight.squeeze(1).unsqueeze(0)).sum(dim=-1)
        if self.conv.bias is not None:
            out = out + self.conv.bias.unsqueeze(0)
        new_state = window[:, :, 1:]
        return out, new_state


class sLSTMBlock(nn.Module):
    """
    Scalar-memory xLSTM Block (Beck et al., 2024):
    - Exponential input & forget gating with log-space stabilizer m_t (prevents overflow)
    - Normalizer state n_t for stabilized cell readout
    - Multi-head block-diagonal recurrent mixing + GroupNorm + gated MLP projection
    Runs in pure PyTorch (100% CUDA & AMD ROCm compatible).
    """
    def __init__(self, d_model, num_heads=4, dropout=0.1, conv_kernel=4):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.norm = RMSNorm(d_model)
        self.conv = CausalConv1d(d_model, kernel_size=conv_kernel)

        # Input projections for i, f, z, o gates
        self.W_if = nn.Linear(d_model, 2 * d_model)
        self.W_zo = nn.Linear(d_model, 2 * d_model)

        # Block-diagonal (per-head) recurrent weights: [H, dh, 4 * dh]
        self.R = nn.Parameter(torch.empty(num_heads, self.head_dim, 4 * self.head_dim))
        nn.init.xavier_uniform_(self.R)

        # Initialize forget bias positive for good gradient/memory flow
        with torch.no_grad():
            self.W_if.bias[d_model:].fill_(2.0)

        self.group_norm = nn.GroupNorm(num_heads, d_model)

        # Post up-projection gated MLP (4/3x expand)
        up_dim = int(round((4 * d_model / 3) / 32) * 32)
        up_dim = max(up_dim, 64)
        self.up_gate = nn.Linear(d_model, up_dim, bias=False)
        self.up_val = nn.Linear(d_model, up_dim, bias=False)
        self.down_proj = nn.Linear(up_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def _recurrence_step(self, x_conv_t, x_raw_t, state):
        """
        Single sLSTM recurrence step in float32 for numerical stability.
        x_conv_t, x_raw_t: [B, d_model]
        state: tuple (h, c, n, m) each [B, H, dh]
        """
        B = x_raw_t.size(0)
        H, dh = self.num_heads, self.head_dim
        orig_dtype = x_raw_t.dtype

        if state is None:
            h_prev = torch.zeros(B, H, dh, device=x_raw_t.device, dtype=torch.float32)
            c_prev = torch.zeros(B, H, dh, device=x_raw_t.device, dtype=torch.float32)
            n_prev = torch.zeros(B, H, dh, device=x_raw_t.device, dtype=torch.float32)
            m_prev = torch.zeros(B, H, dh, device=x_raw_t.device, dtype=torch.float32)
        else:
            h_prev, c_prev, n_prev, m_prev = state

        if_in = self.W_if(x_conv_t).view(B, H, 2, dh)
        zo_in = self.W_zo(x_raw_t).view(B, H, 2, dh)

        # Block-diagonal recurrent mixing: [B, H, dh] x [H, dh, 4*dh] -> [B, H, 4*dh]
        r_proj = torch.einsum("bhd,hdk->bhk", h_prev.to(self.R.dtype), self.R).view(B, H, 4, dh)

        with torch.amp.autocast(device_type=x_raw_t.device.type, enabled=False):
            i_tilde = (if_in[:, :, 0] + r_proj[:, :, 0]).float()
            f_tilde = (if_in[:, :, 1] + r_proj[:, :, 1]).float()
            z_tilde = (zo_in[:, :, 0] + r_proj[:, :, 2]).float()
            o_tilde = (zo_in[:, :, 1] + r_proj[:, :, 3]).float()

            # Clamp pre-activations slightly for extra safety on long sequences
            i_tilde = i_tilde.clamp(-15.0, 15.0)
            f_tilde = F.logsigmoid(f_tilde)  # <= 0 guarantees bounded cumulative decay

            # Log-space stabilizer
            if state is None:
                m_t = i_tilde
            else:
                m_t = torch.maximum(f_tilde + m_prev, i_tilde)

            i_t = torch.exp(i_tilde - m_t)
            f_t = torch.exp(f_tilde + m_prev - m_t) if state is not None else torch.zeros_like(i_t)

            z_t = torch.tanh(z_tilde)
            o_t = torch.sigmoid(o_tilde)

            c_t = f_t * c_prev + i_t * z_t
            n_t = f_t * n_prev + i_t
            denom = torch.maximum(n_t.abs(), torch.exp(-m_t))
            h_t = o_t * (c_t / (denom + 1e-6))

        h_flat = h_t.to(orig_dtype).reshape(B, self.d_model)
        h_norm = self.group_norm(h_flat)
        out = self.down_proj(self.dropout(F.gelu(self.up_gate(h_norm)) * self.up_val(h_norm)))
        return out, (h_t, c_t, n_t, m_t)

    def forward(self, x):
        # x: [B, T, d_model]
        B, T, _ = x.shape
        x_norm = self.norm(x)
        x_conv = F.silu(self.conv(x_norm))

        state = None
        outputs = []
        for t in range(T):
            out_t, state = self._recurrence_step(x_conv[:, t, :], x_norm[:, t, :], state)
            outputs.append(out_t.unsqueeze(1))

        return x + self.dropout(torch.cat(outputs, dim=1))

    def forward_step(self, x_step, state=None):
        """
        Single O(1) recurrent decoding step.
        x_step: [B, d_model]
        state: dict {'conv': ..., 'slstm': ...} or None
        """
        x_norm = self.norm(x_step)
        conv_state = state["conv"] if state is not None else None
        slstm_state = state["slstm"] if state is not None else None

        x_conv, new_conv = self.conv.forward_step(x_norm, conv_state)
        x_conv = F.silu(x_conv)
        out_t, new_slstm = self._recurrence_step(x_conv, x_norm, slstm_state)

        new_state = {"conv": new_conv, "slstm": new_slstm}
        return x_step + self.dropout(out_t), new_state


class mLSTMBlock(nn.Module):
    """
    Matrix-memory xLSTM Block (Beck et al., 2024):
    - Stores a matrix memory C_t in R^{dh x dh} per head via key-value outer products
    - Exponential gating with log-space stabilization
    - Exact PARALLEL matrix formulation for fast GPU training AND mathematically
      equivalent O(1)-memory RECURRENT step formulation for autoregressive decoding!
    """
    def __init__(self, d_model, num_heads=4, expand=2, dropout=0.1, conv_kernel=4):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.inner_dim = d_model * expand
        assert self.inner_dim % num_heads == 0
        self.head_dim = self.inner_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm = RMSNorm(d_model)
        # Up-projection into memory branch (x_mlstm) and output gate branch (x_gate)
        self.up_proj = nn.Linear(d_model, 2 * self.inner_dim, bias=False)
        self.conv = CausalConv1d(self.inner_dim, kernel_size=conv_kernel)
        self.learnable_skip = nn.Parameter(torch.ones(self.inner_dim))

        # Q, K, V projections
        self.q_proj = nn.Linear(self.inner_dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(self.inner_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(self.inner_dim, self.inner_dim, bias=False)

        # Scalar per-head input & forget gate pre-activations from concatenated [q, k, v]
        self.i_gate = nn.Linear(3 * self.inner_dim, num_heads)
        self.f_gate = nn.Linear(3 * self.inner_dim, num_heads)
        with torch.no_grad():
            self.f_gate.bias.fill_(2.5)
            self.i_gate.bias.fill_(0.0)

        self.group_norm = nn.GroupNorm(num_heads, self.inner_dim)
        self.down_proj = nn.Linear(self.inner_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        Parallel matrix formulation of mLSTM (exact equivalence to recurrent step form).
        x: [B, T, d_model]
        """
        B, T, _ = x.shape
        H, dh = self.num_heads, self.head_dim
        orig_dtype = x.dtype

        x_norm = self.norm(x)
        x_mlstm, x_gate = self.up_proj(x_norm).chunk(2, dim=-1)  # [B, T, inner_dim]

        x_conv = F.silu(self.conv(x_mlstm))
        q = self.q_proj(x_conv)
        k = self.k_proj(x_conv)
        v = self.v_proj(x_mlstm)

        qkv_cat = torch.cat([q, k, v], dim=-1)  # [B, T, 3 * inner_dim]
        i_tilde = self.i_gate(qkv_cat).transpose(1, 2)  # [B, H, T]
        f_tilde = self.f_gate(qkv_cat).transpose(1, 2)  # [B, H, T]

        q_h = q.view(B, T, H, dh).transpose(1, 2)  # [B, H, T, dh]
        k_h = k.view(B, T, H, dh).transpose(1, 2) * self.scale
        v_h = v.view(B, T, H, dh).transpose(1, 2)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            i_f = i_tilde.float().clamp(-15.0, 15.0)
            log_f = F.logsigmoid(f_tilde.float())  # [B, H, T], strictly <= 0

            # Cumulative log forget matrix: log_F[t, s] = sum_{k=s+1}^{t} log_f[k] for t >= s
            log_f_cumsum = torch.cumsum(log_f, dim=-1)  # [B, H, T]
            log_F = log_f_cumsum.unsqueeze(-1) - log_f_cumsum.unsqueeze(-2)  # [B, H, T, T]

            causal_mask = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
            D = log_F + i_f.unsqueeze(-2)  # [B, H, T, T]
            D = D.masked_fill(~causal_mask[None, None, :, :], -1e9)

            M = D.max(dim=-1, keepdim=True).values  # [B, H, T, 1]
            D_stab = torch.exp(D - M) * causal_mask[None, None, :, :].float()

            # Retrieval matrix: [B, H, T, T]
            qk = torch.matmul(q_h.float(), k_h.float().transpose(-2, -1))
            A = D_stab * qk

            # Exact stabilized denominator: max(|sum_s A[t, s]|, exp(-M_t))
            denom = torch.maximum(A.sum(dim=-1, keepdim=True).abs(), torch.exp(-M))
            h_tilde = torch.matmul(A / (denom + 1e-6), v_h.float())  # [B, H, T, dh]

        h_flat = h_tilde.to(orig_dtype).transpose(1, 2).contiguous().view(B * T, self.inner_dim)
        h_norm = self.group_norm(h_flat).view(B, T, self.inner_dim)
        h_out = (h_norm + self.learnable_skip * x_conv) * F.silu(x_gate)
        return x + self.dropout(self.down_proj(h_out))

    def forward_step(self, x_step, state=None):
        """
        O(1)-memory recurrent decoding step for mLSTM (exact match to parallel forward).
        x_step: [B, d_model]
        state: dict {'conv': [B, inner, K-1], 'C': [B, H, dh, dh], 'n': [B, H, dh], 'm': [B, H, 1]}
        """
        B = x_step.size(0)
        H, dh = self.num_heads, self.head_dim
        orig_dtype = x_step.dtype

        x_norm = self.norm(x_step)
        x_mlstm, x_gate = self.up_proj(x_norm).chunk(2, dim=-1)

        conv_state = state["conv"] if state is not None else None
        x_conv, new_conv = self.conv.forward_step(x_mlstm, conv_state)
        x_conv = F.silu(x_conv)

        q = self.q_proj(x_conv)
        k = self.k_proj(x_conv)
        v = self.v_proj(x_mlstm)

        qkv_cat = torch.cat([q, k, v], dim=-1)
        i_tilde = self.i_gate(qkv_cat).unsqueeze(-1)  # [B, H, 1]
        f_tilde = self.f_gate(qkv_cat).unsqueeze(-1)  # [B, H, 1]

        q_h = q.view(B, H, dh)
        k_h = k.view(B, H, dh) * self.scale
        v_h = v.view(B, H, dh)

        with torch.amp.autocast(device_type=x_step.device.type, enabled=False):
            i_f = i_tilde.float().clamp(-15.0, 15.0)
            log_f = F.logsigmoid(f_tilde.float())  # [B, H, 1]

            if state is None:
                C_prev = torch.zeros(B, H, dh, dh, device=x_step.device, dtype=torch.float32)
                n_prev = torch.zeros(B, H, dh, device=x_step.device, dtype=torch.float32)
                m_t = i_f
                f_t = torch.zeros_like(i_f)
            else:
                C_prev, n_prev, m_prev = state["C"], state["n"], state["m"]
                m_t = torch.maximum(log_f + m_prev, i_f)
                f_t = torch.exp(log_f + m_prev - m_t)

            i_t = torch.exp(i_f - m_t)  # [B, H, 1]

            # Outer product v_t k_t^T: [B, H, dh, dh]
            vk_outer = torch.einsum("bhd,bhk->bhdk", v_h.float(), k_h.float())
            C_t = f_t.unsqueeze(-1) * C_prev + i_t.unsqueeze(-1) * vk_outer
            n_t = f_t * n_prev + i_t * k_h.float()

            # Readout: C_t q_t / max(|n_t^T q_t|, exp(-m_t))
            num = torch.einsum("bhdk,bhk->bhd", C_t, q_h.float())
            nq = (n_t * q_h.float()).sum(dim=-1, keepdim=True)  # [B, H, 1]
            denom = torch.maximum(nq.abs(), torch.exp(-m_t))
            h_tilde = num / (denom + 1e-6)  # [B, H, dh]

        h_flat = h_tilde.to(orig_dtype).reshape(B, self.inner_dim)
        h_norm = self.group_norm(h_flat)
        h_out = (h_norm + self.learnable_skip * x_conv) * F.silu(x_gate)
        out = x_step + self.dropout(self.down_proj(h_out))

        new_state = {"conv": new_conv, "C": C_t, "n": n_t, "m": m_t}
        return out, new_state


class XLSTMDecoderLayer(nn.Module):
    """xLSTM block followed by optional cross-attention over encoder states."""
    def __init__(self, d_model, num_heads=4, block_type="mlstm", use_cross_attn=True, dropout=0.1):
        super().__init__()
        self.block_type = block_type.lower()
        self.use_cross_attn = use_cross_attn

        if self.block_type == "slstm":
            self.xlstm = sLSTMBlock(d_model, num_heads=num_heads, dropout=dropout)
        else:
            self.xlstm = mLSTMBlock(d_model, num_heads=num_heads, dropout=dropout)

        if use_cross_attn:
            self.cross_norm = RMSNorm(d_model)
            self.cross_attn = MultiHeadAttention(d_model, num_heads=num_heads, dropout=dropout, use_rope=False)
            self.dropout = nn.Dropout(dropout)

    def forward(self, y, enc_outputs, src_mask=None, return_cross_attn=False):
        y = self.xlstm(y)
        cross_weights = None
        if self.use_cross_attn:
            ca_out, cross_weights, _ = self.cross_attn(
                self.cross_norm(y),
                key_value=enc_outputs,
                key_padding_mask=src_mask,
                is_causal=False,
                is_cross_attn=True,
                return_weights=return_cross_attn,
            )
            y = y + self.dropout(ca_out)
        return y, cross_weights

    def forward_step(self, y_step, enc_outputs, src_mask=None, layer_state=None, return_cross_attn=False):
        xlstm_state = layer_state["xlstm"] if layer_state is not None else None
        cross_cache = layer_state["cross"] if layer_state is not None else None

        y_step, new_xlstm = self.xlstm.forward_step(y_step, xlstm_state)
        cross_weights = None
        new_cross_cache = cross_cache

        if self.use_cross_attn:
            ca_out, cw, new_cross_cache = self.cross_attn(
                self.cross_norm(y_step.unsqueeze(1)),
                key_value=enc_outputs,
                key_padding_mask=src_mask,
                is_causal=False,
                kv_cache=cross_cache,
                is_cross_attn=True,
                return_weights=return_cross_attn,
            )
            y_step = y_step + self.dropout(ca_out.squeeze(1))
            if return_cross_attn and cw is not None:
                cross_weights = cw.squeeze(1)

        new_state = {"xlstm": new_xlstm, "cross": new_cross_cache}
        return y_step, cross_weights, new_state


class XLSTMSeq2Seq(nn.Module):
    """
    Encoder-Decoder xLSTM Transliteration Model (Beck et al., 2024).
    Supports:
    - xlstm_variant='hybrid': alternates mLSTM and sLSTM blocks (as recommended in the paper)
    - xlstm_variant='mlstm': pure matrix-memory xLSTM (parallel training + O(1) recurrent inference)
    - xlstm_variant='slstm': pure scalar-memory xLSTM with exponential gating
    - Optional bidirectional encoder (forward + reversed xLSTM stack projected to d_model)
    - Cross-attention bridge over encoder states (exposes alignment maps for 3x3 heatmaps)
    """
    def __init__(
        self,
        src_vocab_size,
        tgt_vocab_size,
        d_model=256,
        num_heads=4,
        enc_layers=2,
        dec_layers=2,
        xlstm_variant="hybrid",
        bidirectional=True,
        use_cross_attn=True,
        dropout=0.1,
        pad_idx=PAD_IDX,
    ):
        super().__init__()
        self.src_vocab_size = src_vocab_size
        self.tgt_vocab_size = tgt_vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.xlstm_variant = xlstm_variant.lower()
        self.bidirectional = bidirectional
        self.use_attention = use_cross_attn
        self.pad_idx = pad_idx

        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_idx)
        self.emb_dropout = nn.Dropout(dropout)

        def _block_type(idx):
            if self.xlstm_variant == "mlstm":
                return "mlstm"
            elif self.xlstm_variant == "slstm":
                return "slstm"
            # Hybrid: mLSTM on even layers, sLSTM on odd layers
            return "mlstm" if idx % 2 == 0 else "slstm"

        def _make_block(btype):
            return sLSTMBlock(d_model, num_heads=num_heads, dropout=dropout) if btype == "slstm" else mLSTMBlock(d_model, num_heads=num_heads, dropout=dropout)

        self.enc_fwd = nn.ModuleList([_make_block(_block_type(i)) for i in range(enc_layers)])
        if bidirectional:
            self.enc_bwd = nn.ModuleList([_make_block(_block_type(i)) for i in range(enc_layers)])
            self.enc_merge = nn.Linear(2 * d_model, d_model, bias=False)
        else:
            self.enc_bwd = None
            self.enc_merge = None
        self.encoder_norm = RMSNorm(d_model)

        self.decoder_layers = nn.ModuleList([
            XLSTMDecoderLayer(
                d_model,
                num_heads=num_heads,
                block_type=_block_type(i),
                use_cross_attn=use_cross_attn,
                dropout=dropout,
            )
            for i in range(dec_layers)
        ])
        self.decoder_norm = RMSNorm(d_model)
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def create_mask(self, seq):
        return seq != self.pad_idx

    def _reverse_unpadded(self, x, mask):
        """Reverses only the non-padded prefix of each sequence in the batch."""
        B, T, D = x.shape
        lengths = mask.sum(dim=1)  # [B]
        out = torch.zeros_like(x)
        for b in range(B):
            L = int(lengths[b].item())
            if L > 0:
                out[b, :L] = torch.flip(x[b, :L], dims=[0])
        return out

    def encode(self, src):
        src_mask = self.create_mask(src)
        emb = self.emb_dropout(self.src_embedding(src))

        h_fwd = emb
        for layer in self.enc_fwd:
            h_fwd = layer(h_fwd)

        if self.bidirectional:
            h_bwd = self._reverse_unpadded(emb, src_mask)
            for layer in self.enc_bwd:
                h_bwd = layer(h_bwd)
            h_bwd = self._reverse_unpadded(h_bwd, src_mask)
            enc_outputs = self.enc_merge(torch.cat([h_fwd, h_bwd], dim=-1))
        else:
            enc_outputs = h_fwd

        return self.encoder_norm(enc_outputs), src_mask

    def forward(self, src, tgt, teacher_forcing_ratio=1.0):
        """
        Parallel sequence forward pass (for mLSTM) / fast unrolled pass (for sLSTM).
        Returns [B, tgt_len, tgt_vocab_size] matching Seq2SeqModel & TransformerSeq2Seq.
        """
        B, tgt_len = tgt.shape
        enc_outputs, src_mask = self.encode(src)

        tgt_in = tgt[:, :-1]
        y = self.emb_dropout(self.tgt_embedding(tgt_in))

        cross_weights = None
        for idx, layer in enumerate(self.decoder_layers):
            is_last = idx == len(self.decoder_layers) - 1
            y, cw = layer(y, enc_outputs, src_mask=src_mask, return_cross_attn=is_last)
            if is_last:
                cross_weights = cw

        logits = self.fc_out(self.decoder_norm(y))  # [B, tgt_len - 1, V]
        outputs = torch.zeros(B, tgt_len, self.tgt_vocab_size, device=src.device, dtype=logits.dtype)
        outputs[:, 1:, :] = logits
        return outputs, cross_weights

    def init_decode_state(self, src):
        enc_outputs, src_mask = self.encode(src)
        return {
            "enc_outputs": enc_outputs,
            "src_mask": src_mask,
            "layer_states": [None] * len(self.decoder_layers),
        }

    def decode_step(self, token_input, state):
        """Single O(1)-memory autoregressive decoding step."""
        y_step = self.tgt_embedding(token_input)  # [B, d_model]
        new_states = []
        cross_weights = None

        for idx, layer in enumerate(self.decoder_layers):
            is_last = idx == len(self.decoder_layers) - 1
            y_step, cw, lstate = layer.forward_step(
                y_step,
                state["enc_outputs"],
                src_mask=state["src_mask"],
                layer_state=state["layer_states"][idx],
                return_cross_attn=is_last,
            )
            new_states.append(lstate)
            if is_last:
                cross_weights = cw

        logits = self.fc_out(self.decoder_norm(y_step))
        new_state = {
            "enc_outputs": state["enc_outputs"],
            "src_mask": state["src_mask"],
            "layer_states": new_states,
        }
        return logits, new_state, cross_weights

    def decode_greedy(self, src, max_len=40):
        """Batched O(1)-state greedy decoding with early stopping on <eos>."""
        self.eval()
        with torch.no_grad():
            B = src.size(0)
            state = self.init_decode_state(src)
            dec_input = torch.full((B,), SOS_IDX, dtype=torch.long, device=src.device)
            finished = torch.zeros(B, dtype=torch.bool, device=src.device)

            predicted_tokens = []
            all_attentions = [] if self.use_attention else None

            for _ in range(max_len):
                logits, state, attn_weights = self.decode_step(dec_input, state)
                top1 = logits.argmax(dim=-1)
                top1 = torch.where(finished, torch.full_like(top1, EOS_IDX), top1)
                predicted_tokens.append(top1.unsqueeze(1))
                if self.use_attention and attn_weights is not None:
                    all_attentions.append(attn_weights.unsqueeze(1))

                finished = finished | (top1 == EOS_IDX)
                dec_input = top1
                if finished.all():
                    break

            predictions = torch.cat(predicted_tokens, dim=1)
            attentions = torch.cat(all_attentions, dim=1) if (self.use_attention and all_attentions) else None
            return predictions, attentions
