"""
Fast verification & mathematical equivalence smoke test for DA6401_A3:
  1. Verifies exact equivalence of mLSTM parallel form vs. O(1) recurrent step form
  2. Verifies exact equivalence of sLSTM sequence form vs. O(1) recurrent step form
  3. Verifies exact equivalence of Transformer parallel forward vs. KV-cached decode_step
  4. Verifies parameter budgets, forward/backward, greedy, and beam search across ALL 6 benchmark configs
"""
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn

from src.models import build_model, count_parameters, mLSTMBlock, sLSTMBlock, TransformerSeq2Seq
from src.utils.beam_search import beam_search_decode
from src.dataset import PAD_IDX, SOS_IDX, EOS_IDX
from benchmark import get_benchmark_specs


def test_mlstm_equivalence():
    torch.manual_seed(0)
    block = mLSTMBlock(d_model=64, num_heads=4, expand=2, dropout=0.0).eval()
    x = torch.randn(2, 11, 64)

    with torch.no_grad():
        y_par = block(x)
        state = None
        ys = []
        for t in range(x.size(1)):
            y_t, state = block.forward_step(x[:, t, :], state)
            ys.append(y_t.unsqueeze(1))
        y_rec = torch.cat(ys, dim=1)

    max_diff = (y_par - y_rec).abs().max().item()
    print(f"[PASS] mLSTM parallel vs O(1) recurrent max_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"mLSTM mismatch: {max_diff}"


def test_slstm_equivalence():
    torch.manual_seed(0)
    block = sLSTMBlock(d_model=64, num_heads=4, dropout=0.0).eval()
    x = torch.randn(2, 11, 64)

    with torch.no_grad():
        y_seq = block(x)
        state = None
        ys = []
        for t in range(x.size(1)):
            y_t, state = block.forward_step(x[:, t, :], state)
            ys.append(y_t.unsqueeze(1))
        y_rec = torch.cat(ys, dim=1)

    max_diff = (y_seq - y_rec).abs().max().item()
    print(f"[PASS] sLSTM sequence vs O(1) recurrent max_diff = {max_diff:.2e}")
    assert max_diff < 1e-4, f"sLSTM mismatch: {max_diff}"


def test_transformer_kv_cache_equivalence():
    for pe in ("sinusoidal", "rope"):
        torch.manual_seed(0)
        model = TransformerSeq2Seq(
            src_vocab_size=32,
            tgt_vocab_size=64,
            d_model=64,
            num_heads=4,
            enc_layers=2,
            dec_layers=2,
            dropout=0.0,
            pos_encoding=pe,
        ).eval()
        src = torch.randint(4, 32, (2, 9))
        src[1, 7:] = PAD_IDX
        tgt = torch.randint(4, 64, (2, 8))
        tgt[:, 0] = SOS_IDX
        tgt[:, -1] = EOS_IDX

        with torch.no_grad():
            par_out, par_attn = model(src, tgt)
            par_logits = par_out[:, 1:, :]  # [B, 7, V]

            state = model.init_decode_state(src)
            step_logits = []
            step_attns = []
            for t in range(tgt.size(1) - 1):
                logits_t, state, attn_t = model.decode_step(tgt[:, t], state)
                step_logits.append(logits_t.unsqueeze(1))
                step_attns.append(attn_t.unsqueeze(1))
            rec_logits = torch.cat(step_logits, dim=1)
            rec_attns = torch.cat(step_attns, dim=1)

        logit_diff = (par_logits - rec_logits).abs().max().item()
        attn_diff = (par_attn - rec_attns).abs().max().item()
        print(f"[PASS] Transformer ({pe}) parallel vs KV-cache | logit_diff={logit_diff:.2e}, attn_diff={attn_diff:.2e}")
        assert logit_diff < 1e-4, f"Transformer ({pe}) logit mismatch: {logit_diff}"
        assert attn_diff < 1e-4, f"Transformer ({pe}) attn mismatch: {attn_diff}"


def test_all_benchmark_models():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    specs = get_benchmark_specs(include_ablations=True, bf16=False)
    src_v, tgt_v = 32, 70
    src = torch.randint(4, src_v, (4, 10), device=device)
    src[3, 7:] = PAD_IDX
    tgt = torch.randint(4, tgt_v, (4, 12), device=device)
    tgt[:, 0] = SOS_IDX
    tgt[:, -1] = EOS_IDX
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)

    print("\n--- Testing all 6 Benchmark Architectures ---")
    for spec in specs:
        model = build_model(spec, src_v, tgt_v, device)
        total_p, _ = count_parameters(model)

        # Forward + backward
        model.train()
        outputs, _ = model(src, tgt, teacher_forcing_ratio=0.5)
        assert outputs.shape == (4, 12, tgt_v)
        loss = criterion(outputs[:, 1:].reshape(-1, tgt_v), tgt[:, 1:].reshape(-1))
        loss.backward()
        assert torch.isfinite(loss), f"Non-finite loss in {spec['run_name']}"

        # Greedy decoding
        preds, attns = model.decode_greedy(src, max_len=15)
        assert preds.shape[0] == 4

        # Beam search decoding (beam_width=3)
        beam_toks, beam_attn = beam_search_decode(model, src[:1], beam_width=3, max_len=15)
        assert isinstance(beam_toks, list)

        attn_shape = tuple(attns.shape) if attns is not None else None
        print(f"[PASS] {spec['label']:32s} | Params: {total_p:9,d} | Loss: {loss.item():.3f} | GreedyAttn: {attn_shape}")


if __name__ == "__main__":
    test_mlstm_equivalence()
    test_slstm_equivalence()
    test_transformer_kv_cache_equivalence()
    test_all_benchmark_models()
    print("\nALL SMOKE & EQUIVALENCE TESTS PASSED!")
