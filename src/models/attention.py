import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    """
    Bahdanau (Additive) Attention Mechanism:
    score(s_t, h_i) = v^T * tanh(W_s * s_t + W_h * h_i)
    """
    def __init__(self, dec_hidden_size, enc_output_dim, attn_dim=None):
        super(BahdanauAttention, self).__init__()
        
        self.attn_dim = attn_dim if attn_dim is not None else dec_hidden_size
        self.W_s = nn.Linear(dec_hidden_size, self.attn_dim, bias=False)
        self.W_h = nn.Linear(enc_output_dim, self.attn_dim, bias=False)
        self.v = nn.Linear(self.attn_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        """
        dec_hidden: [batch_size, dec_hidden_size] (top layer hidden state of decoder)
        enc_outputs: [batch_size, src_len, enc_output_dim]
        mask: Optional boolean tensor [batch_size, src_len] where True indicates valid tokens, False indicates PAD.

        Returns:
            context: [batch_size, 1, enc_output_dim]
            attn_weights: [batch_size, src_len]
        """
        # dec_hidden: [batch_size, dec_hidden_size] -> [batch_size, 1, attn_dim]
        query = self.W_s(dec_hidden).unsqueeze(1)
        
        # enc_outputs: [batch_size, src_len, enc_output_dim] -> [batch_size, src_len, attn_dim]
        keys = self.W_h(enc_outputs)
        
        # Energy: [batch_size, src_len, attn_dim] -> [batch_size, src_len, 1] -> [batch_size, src_len]
        energy = self.v(torch.tanh(query + keys)).squeeze(-1)

        # Mask padding tokens if mask is provided
        if mask is not None:
            energy = energy.masked_fill(~mask, -1e9)

        # Softmax over source length: [batch_size, src_len]
        attn_weights = F.softmax(energy, dim=-1)

        # Context vector: [batch_size, 1, src_len] @ [batch_size, src_len, enc_output_dim]
        # -> [batch_size, 1, enc_output_dim]
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs)

        return context, attn_weights


class LuongAttention(nn.Module):
    """
    Luong (Multiplicative / General) Attention Mechanism:
    score(s_t, h_i) = s_t^T * W * h_i
    """
    def __init__(self, dec_hidden_size, enc_output_dim):
        super(LuongAttention, self).__init__()
        self.W = nn.Linear(enc_output_dim, dec_hidden_size, bias=False)

    def forward(self, dec_hidden, enc_outputs, mask=None):
        """
        dec_hidden: [batch_size, dec_hidden_size]
        enc_outputs: [batch_size, src_len, enc_output_dim]
        mask: Optional boolean tensor [batch_size, src_len]

        Returns:
            context: [batch_size, 1, enc_output_dim]
            attn_weights: [batch_size, src_len]
        """
        # Projected encoder keys: [batch_size, src_len, dec_hidden_size]
        keys = self.W(enc_outputs)
        
        # Query: [batch_size, 1, dec_hidden_size]
        query = dec_hidden.unsqueeze(1)
        
        # Energy: [batch_size, src_len]
        energy = torch.bmm(keys, query.transpose(1, 2)).squeeze(-1)

        if mask is not None:
            energy = energy.masked_fill(~mask, -1e9)

        attn_weights = F.softmax(energy, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs)

        return context, attn_weights
