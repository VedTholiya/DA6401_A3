from .encoder import Encoder
from .attention import BahdanauAttention, LuongAttention
from .decoder import Decoder
from .seq2seq import Seq2SeqModel
from .transformer import TransformerSeq2Seq, RMSNorm, MultiHeadAttention, RotaryPositionalEmbedding
from .xlstm import XLSTMSeq2Seq, sLSTMBlock, mLSTMBlock
from ..dataset import PAD_IDX


def count_parameters(model):
    """Returns total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_model(cfg, src_vocab_size, tgt_vocab_size, device):
    """
    Unified model factory supporting:
    - 'vanilla': Classic RNN/GRU/LSTM Seq2Seq without attention
    - 'attention': Classic RNN/GRU/LSTM Seq2Seq with Bahdanau or Luong attention
    - 'transformer': From-scratch Encoder-Decoder Transformer (Pre-LN RMSNorm, SwiGLU, Sinusoidal/RoPE)
    - 'xlstm': From-scratch pure-PyTorch xLSTM (sLSTM / mLSTM / hybrid + optional cross-attention)
    """
    arch = str(cfg.get("arch", "")).lower()
    if not arch:
        arch = "attention" if cfg.get("use_attention", False) else "vanilla"

    if arch == "transformer":
        model = TransformerSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=int(cfg.get("d_model", cfg.get("hidden_size", 256))),
            num_heads=int(cfg.get("num_heads", 4)),
            enc_layers=int(cfg.get("enc_layers", 3)),
            dec_layers=int(cfg.get("dec_layers", 3)),
            d_ff=cfg.get("d_ff", None),
            dropout=float(cfg.get("dropout", 0.1)),
            pos_encoding=str(cfg.get("pos_encoding", "sinusoidal")),
            pad_idx=PAD_IDX,
        )
    elif arch == "xlstm":
        model = XLSTMSeq2Seq(
            src_vocab_size=src_vocab_size,
            tgt_vocab_size=tgt_vocab_size,
            d_model=int(cfg.get("d_model", cfg.get("hidden_size", 192))),
            num_heads=int(cfg.get("num_heads", 4)),
            enc_layers=int(cfg.get("enc_layers", 2)),
            dec_layers=int(cfg.get("dec_layers", 2)),
            xlstm_variant=str(cfg.get("xlstm_variant", "hybrid")),
            bidirectional=bool(cfg.get("bidirectional", True)),
            use_cross_attn=bool(cfg.get("use_cross_attn", True)),
            dropout=float(cfg.get("dropout", 0.1)),
            pad_idx=PAD_IDX,
        )
    elif arch in ("vanilla", "attention"):
        use_attention = arch == "attention" or bool(cfg.get("use_attention", False))
        hidden_size = int(cfg.get("hidden_size", 256))
        embedding_size = int(cfg.get("embedding_size", 128))
        enc_layers = int(cfg.get("enc_layers", 2))
        dec_layers = int(cfg.get("dec_layers", 2))
        cell_type = str(cfg.get("cell_type", "LSTM")).upper()
        bidirectional = bool(cfg.get("bidirectional", False))
        dropout = float(cfg.get("dropout", 0.2))
        attention_type = str(cfg.get("attention_type", "bahdanau")).lower()

        encoder = Encoder(
            vocab_size=src_vocab_size,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            num_layers=enc_layers,
            cell_type=cell_type,
            bidirectional=bidirectional,
            dropout=dropout,
            pad_idx=PAD_IDX,
        )
        enc_output_dim = hidden_size * (2 if bidirectional else 1)
        decoder = Decoder(
            vocab_size=tgt_vocab_size,
            embedding_size=embedding_size,
            hidden_size=hidden_size,
            enc_output_dim=enc_output_dim,
            num_layers=dec_layers,
            cell_type=cell_type,
            use_attention=use_attention,
            attention_type=attention_type,
            dropout=dropout,
            pad_idx=PAD_IDX,
        )
        model = Seq2SeqModel(encoder, decoder, device=device)
    else:
        raise ValueError(f"Unsupported arch: {arch}. Choose from 'vanilla', 'attention', 'transformer', 'xlstm'.")

    return model.to(device)
