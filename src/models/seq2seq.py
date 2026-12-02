import random
import torch
import torch.nn as nn
from ..dataset import SOS_IDX, EOS_IDX, PAD_IDX

class Seq2SeqModel(nn.Module):
    """
    Complete Sequence-to-Sequence transliteration model.
    Connects Encoder and Decoder with teacher forcing and attention support.
    """
    def __init__(self, encoder, decoder, device=None):
        super(Seq2SeqModel, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def create_mask(self, src):
        """Returns boolean mask where True indicates non-padding tokens."""
        return (src != PAD_IDX)

    def forward(self, src, tgt, teacher_forcing_ratio=0.5):
        """
        Training forward pass.
        src: [batch_size, src_len]
        tgt: [batch_size, tgt_len] (starts with <sos>, ends with <eos>)
        teacher_forcing_ratio: float probability [0, 1] of using ground truth token as next input
        
        Returns:
            outputs: [batch_size, tgt_len, tgt_vocab_size]
            attentions: [batch_size, tgt_len, src_len] or None
        """
        batch_size = src.size(0)
        tgt_len = tgt.size(1)
        tgt_vocab_size = self.decoder.vocab_size

        # Tensor to store decoder outputs
        outputs = torch.zeros(batch_size, tgt_len, tgt_vocab_size, device=src.device)
        
        mask = self.create_mask(src)
        
        # 1. Encode source sequence
        enc_outputs, enc_hidden = self.encoder(src)
        
        # 2. Bridge encoder hidden state to decoder's layer structure
        dec_hidden = self.encoder.bridge_to_decoder(enc_hidden, self.decoder.num_layers)
        
        # 3. First input to decoder is <sos> token
        dec_input = tgt[:, 0]
        
        all_attentions = [] if self.decoder.use_attention else None
        
        for t in range(1, tgt_len):
            logits, dec_hidden, attn_weights = self.decoder.forward_step(
                token_input=dec_input,
                hidden=dec_hidden,
                enc_outputs=enc_outputs,
                mask=mask
            )
            outputs[:, t] = logits
            
            if self.decoder.use_attention and attn_weights is not None:
                all_attentions.append(attn_weights.unsqueeze(1))
                
            # Teacher forcing decision
            use_teacher_forcing = random.random() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            dec_input = tgt[:, t] if use_teacher_forcing else top1

        if self.decoder.use_attention and len(all_attentions) > 0:
            attentions = torch.cat(all_attentions, dim=1)  # [batch_size, tgt_len - 1, src_len]
        else:
            attentions = None

        return outputs, attentions

    def init_decode_state(self, src):
        """Unified decode state initialization for greedy and beam search."""
        mask = self.create_mask(src)
        enc_outputs, enc_hidden = self.encoder(src)
        dec_hidden = self.encoder.bridge_to_decoder(enc_hidden, self.decoder.num_layers)
        return {
            "enc_outputs": enc_outputs,
            "mask": mask,
            "hidden": dec_hidden,
        }

    def decode_step(self, token_input, state):
        """Unified single autoregressive decoding step."""
        logits, new_hidden, attn_weights = self.decoder.forward_step(
            token_input=token_input,
            hidden=state["hidden"],
            enc_outputs=state["enc_outputs"],
            mask=state["mask"],
        )
        new_state = {
            "enc_outputs": state["enc_outputs"],
            "mask": state["mask"],
            "hidden": new_hidden,
        }
        return logits, new_state, attn_weights

    @property
    def use_attention(self):
        return self.decoder.use_attention

    def decode_greedy(self, src, max_len=40):
        """
        Batched greedy inference with early stopping when all sequences hit <eos>.
        src: [batch_size, src_len]
        
        Returns:
            predictions: [batch_size, out_len] tensor of predicted token indices
            attentions: [batch_size, out_len, src_len] attention weights or None
        """
        self.eval()
        with torch.no_grad():
            batch_size = src.size(0)
            state = self.init_decode_state(src)
            
            dec_input = torch.full((batch_size,), SOS_IDX, dtype=torch.long, device=src.device)
            finished = torch.zeros(batch_size, dtype=torch.bool, device=src.device)
            predicted_tokens = []
            all_attentions = [] if self.decoder.use_attention else None
            
            for _ in range(max_len):
                logits, state, attn_weights = self.decode_step(dec_input, state)
                top1 = logits.argmax(dim=-1)
                top1 = torch.where(finished, torch.full_like(top1, EOS_IDX), top1)
                predicted_tokens.append(top1.unsqueeze(1))
                
                if self.decoder.use_attention and attn_weights is not None:
                    all_attentions.append(attn_weights.unsqueeze(1))
                    
                finished = finished | (top1 == EOS_IDX)
                dec_input = top1
                if finished.all():
                    break
                
            predictions = torch.cat(predicted_tokens, dim=1)
            if self.decoder.use_attention and len(all_attentions) > 0:
                attentions = torch.cat(all_attentions, dim=1)
            else:
                attentions = None
                
            return predictions, attentions
