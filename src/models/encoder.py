import torch
import torch.nn as nn

class Encoder(nn.Module):
    """
    Encoder module for character-level Seq2Seq transliteration.
    Supports Vanilla RNN, GRU, and LSTM cells with multi-layer and bidirectional options.
    """
    def __init__(self, vocab_size, embedding_size, hidden_size, num_layers=1,
                 cell_type='LSTM', bidirectional=False, dropout=0.2, pad_idx=0):
        super(Encoder, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_size = embedding_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cell_type = cell_type.upper()
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        
        # Character embedding
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout if dropout > 0 else 0.0)
        
        rnn_dropout = dropout if num_layers > 1 else 0.0
        
        # Select recurrent cell
        if self.cell_type == 'LSTM':
            self.rnn = nn.LSTM(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                bidirectional=bidirectional,
                batch_first=True
            )
        elif self.cell_type == 'GRU':
            self.rnn = nn.GRU(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                bidirectional=bidirectional,
                batch_first=True
            )
        elif self.cell_type == 'RNN':
            self.rnn = nn.RNN(
                input_size=embedding_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                dropout=rnn_dropout,
                bidirectional=bidirectional,
                batch_first=True
            )
        else:
            raise ValueError(f"Unsupported cell_type: {cell_type}. Choose from 'RNN', 'GRU', 'LSTM'.")

        # Linear projection if bidirectional to project (2 * hidden_size) -> hidden_size
        if self.bidirectional:
            self.proj_h = nn.Linear(hidden_size * 2, hidden_size)
            if self.cell_type == 'LSTM':
                self.proj_c = nn.Linear(hidden_size * 2, hidden_size)

    def forward(self, src):
        """
        src: [batch_size, src_len]
        Returns:
            outputs: [batch_size, src_len, hidden_size * num_directions]
            hidden: [num_layers * num_directions, batch_size, hidden_size] (or tuple for LSTM)
        """
        embedded = self.dropout(self.embedding(src))  # [batch_size, src_len, embedding_size]
        outputs, hidden = self.rnn(embedded)
        return outputs, hidden

    def bridge_to_decoder(self, encoder_hidden, dec_layers):
        """
        Converts encoder hidden state to match decoder's (dec_layers, batch_size, hidden_size).
        Handles bidirectional concatenation & projection, and layer mismatch cleanly.
        """
        def project_state(state, proj_layer):
            # state: [num_layers * num_directions, batch_size, hidden_size]
            if self.bidirectional:
                # Group forward and backward states for each layer
                batch_size = state.size(1)
                # state is [enc_layers * 2, batch_size, hidden_size]
                fwd = state[0::2]  # [enc_layers, batch_size, hidden_size]
                bwd = state[1::2]  # [enc_layers, batch_size, hidden_size]
                cat_state = torch.cat([fwd, bwd], dim=-1)  # [enc_layers, batch_size, hidden_size * 2]
                projected = torch.tanh(proj_layer(cat_state))  # [enc_layers, batch_size, hidden_size]
            else:
                projected = state

            # Match dec_layers
            enc_layers = projected.size(0)
            if enc_layers == dec_layers:
                return projected
            elif enc_layers > dec_layers:
                # Take the top `dec_layers`
                return projected[-dec_layers:]
            else:
                # Repeat or pad the highest layer to fill dec_layers
                last_layer = projected[-1:].repeat(dec_layers - enc_layers, 1, 1)
                return torch.cat([projected, last_layer], dim=0)

        if self.cell_type == 'LSTM':
            h, c = encoder_hidden
            dec_h = project_state(h, self.proj_h if self.bidirectional else None)
            dec_c = project_state(c, self.proj_c if self.bidirectional else None)
            return (dec_h, dec_c)
        else:
            return project_state(encoder_hidden, self.proj_h if self.bidirectional else None)
