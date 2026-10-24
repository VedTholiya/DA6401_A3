import os
import argparse
import pandas as pd
import torch

from src.dataset import read_tsv, CharVocab, PAD_IDX
from src.models import Encoder, Decoder, Seq2SeqModel
from src.utils.metrics import compute_word_accuracy, compute_char_accuracy, analyze_errors
from src.utils.beam_search import beam_search_decode
from src.utils.visualization import plot_attention_grid, plot_attention_heatmap


def load_model_from_checkpoint(checkpoint_path, device):
    """
    Reconstructs model architecture and weights from saved checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['config']
    src_vocab = CharVocab.from_dict(checkpoint['src_vocab'])
    tgt_vocab = CharVocab.from_dict(checkpoint['tgt_vocab'])

    encoder = Encoder(
        vocab_size=len(src_vocab),
        embedding_size=cfg['embedding_size'],
        hidden_size=cfg['hidden_size'],
        num_layers=cfg['enc_layers'],
        cell_type=cfg['cell_type'],
        bidirectional=cfg['bidirectional'],
        dropout=cfg.get('dropout', 0.0),
        pad_idx=PAD_IDX
    )

    enc_output_dim = cfg['hidden_size'] * (2 if cfg['bidirectional'] else 1)
    decoder = Decoder(
        vocab_size=len(tgt_vocab),
        embedding_size=cfg['embedding_size'],
        hidden_size=cfg['hidden_size'],
        enc_output_dim=enc_output_dim,
        num_layers=cfg['dec_layers'],
        cell_type=cfg['cell_type'],
        use_attention=cfg['use_attention'],
        attention_type=cfg.get('attention_type', 'bahdanau'),
        dropout=cfg.get('dropout', 0.0),
        pad_idx=PAD_IDX
    )

    model = Seq2SeqModel(encoder, decoder, device=device).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"Loaded checkpoint from {checkpoint_path}")
    print(f"Architecture: {'Attention' if cfg['use_attention'] else 'Vanilla'} {cfg['cell_type']} | Best Val Acc: {checkpoint.get('val_word_acc', 0.0):.2f}%")
    return model, src_vocab, tgt_vocab, cfg


def evaluate_test_set(model, src_vocab, tgt_vocab, test_pairs, beam_width=1, device='cpu', max_samples=None):
    """
    Evaluates model across test pairs using either greedy (beam_width=1) or beam search.
    """
    if max_samples:
        test_pairs = test_pairs[:max_samples]

    sources = []
    targets = []
    predictions = []
    attention_records = []

    print(f"\nEvaluating on {len(test_pairs)} test samples (Beam Width={beam_width})...")

    for src_text, tgt_text in test_pairs:
        src_encoded = src_vocab.encode(src_text, add_sos=False, add_eos=True)
        src_tensor = torch.tensor([src_encoded], dtype=torch.long, device=device)

        if beam_width > 1:
            pred_tokens, attn = beam_search_decode(model, src_tensor, beam_width=beam_width)
            pred_text = tgt_vocab.decode(pred_tokens)
        else:
            with torch.no_grad():
                pred_tensor, attn_tensor = model.decode_greedy(src_tensor)
                pred_tokens = pred_tensor[0].cpu().tolist()
                pred_text = tgt_vocab.decode(pred_tokens)
                attn = attn_tensor[0].cpu().numpy() if attn_tensor is not None else None

        sources.append(src_text)
        targets.append(tgt_text)
        predictions.append(pred_text)
        if attn is not None:
            attention_records.append({
                'src': src_text,
                'tgt': tgt_text,
                'pred': pred_text,
                'attn': attn
            })

    # Exact word match
    correct = sum(1 for t, p in zip(targets, predictions) if t == p)
    word_acc = (correct / len(targets) * 100.0) if targets else 0.0

    print(f"--> Test Word Accuracy: {word_acc:.2f}% ({correct}/{len(targets)} correct)")
    return sources, targets, predictions, word_acc, attention_records


def main():
    parser = argparse.ArgumentParser(description="Evaluate Transliteration Model on Test Set")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to saved model checkpoint (.pt)")
    parser.add_argument('--test_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')
    parser.add_argument('--beam_width', type=int, default=1, help="1 for Greedy, >1 for Beam Search")
    parser.add_argument('--output_dir', type=str, default=None, help="Folder to save CSV predictions (e.g. predictions_vanilla or predictions_attention)")
    parser.add_argument('--max_samples', type=int, default=None, help="Limit test samples for quick evaluation")
    parser.add_argument('--save_heatmaps', action='store_true', help="Generate and save 3x3 attention heatmap grid")

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    model, src_vocab, tgt_vocab, cfg = load_model_from_checkpoint(args.checkpoint, device)

    # Read test set
    test_pairs = read_tsv(args.test_path)

    # Run evaluation
    sources, targets, predictions, word_acc, attn_records = evaluate_test_set(
        model=model,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        test_pairs=test_pairs,
        beam_width=args.beam_width,
        device=device,
        max_samples=args.max_samples
    )

    # Error analysis
    error_summary = analyze_errors(sources, targets, predictions)
    print("\n--- Error Analysis Breakdown ---")
    print(f"Total Words: {error_summary['total_samples']}")
    print(f"Exact Matches: {error_summary['exact_correct']}")
    print(f"Mean Levenshtein Edit Distance: {error_summary['mean_edit_distance']:.2f}")
    print(f"Error categories: {error_summary['error_breakdown']}")

    # Determine default output directory if not specified
    is_attention = cfg.get('use_attention', False)
    default_dir = 'predictions_attention' if is_attention else 'predictions_vanilla'
    output_dir = args.output_dir if args.output_dir else default_dir
    os.makedirs(output_dir, exist_ok=True)

    # Save CSV
    df = pd.DataFrame({
        'Source_English': sources,
        'Target_Hindi': targets,
        'Predicted_Hindi': predictions,
        'Is_Correct': [t == p for t, p in zip(targets, predictions)]
    })
    csv_file = os.path.join(output_dir, f"test_predictions_{'beam' if args.beam_width > 1 else 'greedy'}.csv")
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"Saved full predictions CSV to: {csv_file}")

    # Print first 10 sample predictions for the report
    print("\n--- First 10 Test Predictions ---")
    for i in range(min(10, len(sources))):
        match = "✓" if targets[i] == predictions[i] else "✗"
        print(f"{i+1}. Input: {sources[i]} | Target: {targets[i]} | Predicted: {predictions[i]} [{match}]")

    # Generate 3x3 Attention Grid if requested / attention is active
    if (args.save_heatmaps or is_attention) and len(attn_records) >= 9:
        heatmap_path = os.path.join(output_dir, "attention_grid_3x3.png")
        plot_attention_grid(attn_records[:9], save_path=heatmap_path)


if __name__ == '__main__':
    main()
