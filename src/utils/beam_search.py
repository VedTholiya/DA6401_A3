import torch
import torch.nn.functional as F
from ..dataset import SOS_IDX, EOS_IDX

def beam_search_decode(model, src_tensor, beam_width=3, max_len=40, length_penalty_alpha=0.6):
    """
    Performs true Beam Search decoding for a single source sequence.
    
    src_tensor: [1, src_len] tensor on model's device
    beam_width: int (number of parallel hypotheses to maintain)
    max_len: int maximum target sequence length
    length_penalty_alpha: float factor for length normalization (Wu et al. 2016)
    
    Returns:
        best_tokens: list of token IDs (excluding SOS and EOS)
        best_attentions: [out_len, src_len] numpy array of attention weights (or None)
    """
    model.eval()
    with torch.no_grad():
        device = src_tensor.device
        mask = model.create_mask(src_tensor)
        
        # 1. Encode source
        enc_outputs, enc_hidden = model.encoder(src_tensor)
        dec_hidden = model.encoder.bridge_to_decoder(enc_hidden, model.decoder.num_layers)

        # Beam structure: (tokens_list, cumulative_log_prob, dec_hidden, attn_list)
        # dec_hidden can be Tensor (RNN/GRU) or tuple of Tensors (LSTM)
        beams = [([SOS_IDX], 0.0, dec_hidden, [])]
        completed_beams = []

        for step in range(max_len):
            all_candidates = []

            for tokens, score, hidden, attns in beams:
                last_token = tokens[-1]
                
                # If hypothesis already generated EOS, move to completed
                if last_token == EOS_IDX:
                    completed_beams.append((tokens, score, hidden, attns))
                    continue

                # Run one decoder step
                token_input = torch.tensor([last_token], dtype=torch.long, device=device)
                logits, new_hidden, attn_weights = model.decoder.forward_step(
                    token_input=token_input,
                    hidden=hidden,
                    enc_outputs=enc_outputs,
                    mask=mask
                )
                
                # Log probabilities: [1, vocab_size]
                log_probs = F.log_softmax(logits, dim=-1).squeeze(0)
                
                # Top beam_width candidates for this beam branch
                top_log_probs, top_indices = torch.topk(log_probs, beam_width)
                
                attn_snapshot = attn_weights.squeeze(0).cpu() if attn_weights is not None else None

                for k in range(beam_width):
                    next_token = top_indices[k].item()
                    cand_score = score + top_log_probs[k].item()
                    cand_tokens = tokens + [next_token]
                    cand_attns = attns + ([attn_snapshot] if attn_snapshot is not None else [])
                    all_candidates.append((cand_tokens, cand_score, new_hidden, cand_attns))

            if not all_candidates:
                break

            # Length normalization function: score / ((5 + len)^alpha / (5 + 1)^alpha)
            def normalize_score(candidate):
                toks, raw_score, _, _ = candidate
                seq_len = len(toks) - 1  # exclude SOS
                lp = ((5.0 + seq_len) / 6.0) ** length_penalty_alpha
                return raw_score / lp

            # Sort all candidates by length-normalized score
            all_candidates.sort(key=normalize_score, reverse=True)
            
            # Keep top beam_width
            beams = all_candidates[:beam_width]

            # Early exit if all top beams have finished with EOS
            if all(b[0][-1] == EOS_IDX for b in beams):
                completed_beams.extend(beams)
                break

        # If no beams finished with EOS within max_len, take whatever is currently in beams
        final_pool = completed_beams if completed_beams else beams

        def final_sort_key(b):
            toks, raw_score, _, _ = b
            seq_len = max(1, len(toks) - 1)
            lp = ((5.0 + seq_len) / 6.0) ** length_penalty_alpha
            return raw_score / lp

        final_pool.sort(key=final_sort_key, reverse=True)
        best_tokens, _, _, best_attns = final_pool[0]

        # Clean tokens (remove SOS and EOS)
        cleaned_tokens = [t for t in best_tokens if t not in [SOS_IDX, EOS_IDX]]
        
        if model.decoder.use_attention and len(best_attns) > 0:
            attentions = torch.stack(best_attns, dim=0).numpy()
        else:
            attentions = None

        return cleaned_tokens, attentions
