import torch
import torch.nn.functional as F
from ..dataset import SOS_IDX, EOS_IDX


def beam_search_decode(model, src_tensor, beam_width=3, max_len=40, length_penalty_alpha=0.6):
    """
    Unified Beam Search decoding for ANY architecture implementing
    `init_decode_state(src)` and `decode_step(token_input, state)`:
      - Vanilla & Attention RNN/GRU/LSTM Seq2Seq
      - Encoder-Decoder Transformer (with KV-cache)
      - Encoder-Decoder xLSTM (with O(1) recurrent state)

    src_tensor: [1, src_len] tensor on model's device
    beam_width: number of parallel hypotheses
    max_len: maximum target sequence length
    length_penalty_alpha: Wu et al. (2016) length normalization factor

    Returns:
        cleaned_tokens: list of token IDs (excluding SOS and EOS)
        attentions: [out_len, src_len] numpy array or None
    """
    model.eval()
    with torch.no_grad():
        device = src_tensor.device
        init_state = model.init_decode_state(src_tensor)
        use_attn = getattr(model, "use_attention", False)

        # Beam tuple: (tokens_list, cumulative_log_prob, decode_state, attn_list)
        beams = [([SOS_IDX], 0.0, init_state, [])]
        completed_beams = []

        def normalize_score(candidate):
            toks, raw_score, _, _ = candidate
            seq_len = max(1, len(toks) - 1)  # exclude SOS
            lp = ((5.0 + seq_len) / 6.0) ** length_penalty_alpha
            return raw_score / lp

        for _ in range(max_len):
            all_candidates = []

            for tokens, score, state, attns in beams:
                last_token = tokens[-1]
                if last_token == EOS_IDX:
                    completed_beams.append((tokens, score, state, attns))
                    continue

                token_input = torch.tensor([last_token], dtype=torch.long, device=device)
                logits, new_state, attn_weights = model.decode_step(token_input, state)

                log_probs = F.log_softmax(logits.float(), dim=-1).squeeze(0)
                k_eff = min(beam_width, log_probs.size(0))
                top_log_probs, top_indices = torch.topk(log_probs, k_eff)

                attn_snapshot = attn_weights.squeeze(0).detach().float().cpu() if attn_weights is not None else None

                for k in range(k_eff):
                    next_token = top_indices[k].item()
                    cand_score = score + top_log_probs[k].item()
                    cand_tokens = tokens + [next_token]
                    cand_attns = attns + ([attn_snapshot] if attn_snapshot is not None else [])
                    all_candidates.append((cand_tokens, cand_score, new_state, cand_attns))

            if not all_candidates:
                break

            all_candidates.sort(key=normalize_score, reverse=True)
            beams = all_candidates[:beam_width]

            if all(b[0][-1] == EOS_IDX for b in beams):
                completed_beams.extend(beams)
                break

        final_pool = completed_beams if completed_beams else beams
        final_pool.sort(key=normalize_score, reverse=True)
        best_tokens, _, _, best_attns = final_pool[0]

        cleaned_tokens = [t for t in best_tokens if t not in (SOS_IDX, EOS_IDX)]

        if use_attn and len(best_attns) > 0:
            attentions = torch.stack(best_attns, dim=0).numpy()
        else:
            attentions = None

        return cleaned_tokens, attentions
