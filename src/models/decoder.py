import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import BahdanauAttention, LuongAttention

class Decoder(nn.Module):
    """
    Unified Decoder module supporting both Vanilla Seq2Seq and Attention-based decoding.
    Handles RNN, GRU, and LSTM cells across multiple layers.
    """
    def __init__(self, vocab_size, embedding_size, hidden_size, enc_output_dim,
                 num_layers=1, cell_type='LSTM', use_attention=False,
                 attention_type='bahdanau', dropout=0.2, pad_idx=0):
        super(Decoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.enc_output_dim = enc_output_dim
        self.num_layers = num_layers
        self.cell_type = cell_type.upper()
        self.use_attention = use_attention
        self.attention_type = attention_type.lower()
        
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout if dropout > 0 else 0.0)
        
        # Determine RNN input size
        if self.use_attention:
            rnn_input_dim = embedding_size + enc_output_dim
            if self.attention_type == 'luong':
                self.attention = LuongAttention(hidden_size, enc_output_dim)
            else:
                self.attention = BahdanauAttention(hidden_size, enc_output_dim)
        else:
            rnn_input_dim = embedding_size
            self.attention = None
            
        rnn_dropout = dropout if num_layers > 1 else 0.0
        
        if self.cell_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=rnn_input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                batch_first=True
            )
        elif self.cell_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=rnn_input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                batch_first=True
            )
        elif self.cell_type == 'RNN':
            self.rnn = nn.RNN(
                input_size=rnn_input_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                batch_first=True
            )
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}")
            
        # Linear classifier to project hidden state (or hidden + context) to vocabulary
        if self.use_attention:
            self.fc_out = nn.Linear(hidden_size + enc_output_dim + embedding_size, vocab_size)
        else:
            self.fc_out = nn.Linear(hidden_size, vocab_size)

    def _get_top_hidden(self, hidden):
        """Helper to get the top layer's hidden state for query calculation."""
        if self.cell_type == 'LSTM':
            return hidden[0][-1]  # h[-1]: [batch_size, hidden_size]
        else:
            return hidden[-1]     # [batch_size, hidden_size]

    def forward_step(self, token_input, hidden, enc_outputs=None, mask=None):
        """
        Single step forward pass of the decoder.
        
        token_input: [batch_size] current input character index
        hidden: current decoder hidden state
        enc_outputs: [batch_size, src_len, enc_output_dim] (required if use_attention=True)
        mask: [batch_size, src_len] source padding mask
        
        Returns:
            logits: [batch_size, vocab_size]
            hidden: updated decoder hidden state
            attn_weights: [batch_size, src_len] or None
        """
        # Embed token: [batch_size] -> [batch_size, 1, embedding_size]
        embedded = self.dropout(self.embedding(token_input.unsqueeze(1)))
        
        if self.use_attention:
            top_hidden = self._get_top_hidden(hidden)
            context, attn_weights = self.attention(top_hidden, enc_outputs, mask)
            # rnn_input: concatenate embedding and context: [batch_size, 1, embedding_size + enc_output_dim]
            rnn_input = torch.cat([embedded, context], dim=-1)
        else:
            rnn_input = embedded
            attn_weights = None
            
        rnn_output, hidden = self.rnn(rnn_input, hidden)
        # rnn_output: [batch_size, 1, hidden_size]
        
        if self.use_attention:
            # Combined representation for prediction: [batch_size, hidden_size + enc_output_dim + embedding_size]
            combined = torch.cat([rnn_output.squeeze(1), context.squeeze(1), embedded.squeeze(1)], dim=-1)
            logits = self.fc_out(combined)
        else:
            logits = self.fc_out(rnn_output.squeeze(1))
            
        return logits, hidden, attn_weights
