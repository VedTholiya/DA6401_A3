import os
import time
import json
import argparse
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.dataset import (
    read_tsv,
    load_aksharantar_splits,
    CharVocab,
    TransliterationDataset,
    collate_transliteration,
)
from src.models import build_model, count_parameters
from src.utils.metrics import analyze_errors
from src.utils.beam_search import beam_search_decode
from src.utils.visualization import plot_attention_grid


def load_model_from_checkpoint(checkpoint_path, device):
    """
    Reconstructs ANY architecture (Vanilla, Attention, Transformer, xLSTM) from a saved checkpoint.
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = checkpoint['config']
    src_vocab = CharVocab.from_dict(checkpoint['src_vocab'])
    tgt_vocab = CharVocab.from_dict(checkpoint['tgt_vocab'])

    model = build_model(cfg, len(src_vocab), len(tgt_vocab), device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    total_params, _ = count_parameters(model)
    arch = cfg.get('arch', 'attention' if cfg.get('use_attention', False) else 'vanilla')
    print(f"Loaded checkpoint: {checkpoint_path}")
    print(f"Architecture: {arch.upper()} | Params: {total_params:,} | Best Val Acc: {checkpoint.get('best_val_word_acc', checkpoint.get('val_word_acc', 0.0)):.2f}%")
    return model, src_vocab, tgt_vocab, cfg, checkpoint


def evaluate_test_set(
    model,
    src_vocab,
    tgt_vocab,
    test_pairs,
    beam_width=1,
    device='cpu',
    batch_size=128,
    max_samples=None,
    max_len=40,
):
    """
    Evaluates any model on test pairs:
      - beam_width == 1: fast batched greedy decoding
      - beam_width > 1:  unified beam search with length normalization
    Returns predictions, metrics, attention records, and timing stats.
    """
    if max_samples:
        test_pairs = test_pairs[:max_samples]

    sources = []
    targets = []
    predictions = []
    attention_records = []

    print(f"\nEvaluating on {len(test_pairs)} test samples (Beam Width={beam_width})...")
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if beam_width == 1:
        dataset = TransliterationDataset(test_pairs, src_vocab, tgt_vocab)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_transliteration)

        with torch.no_grad():
            for batch in loader:
                src_tensor = batch['src'].to(device)
                pred_tensor, attn_tensor = model.decode_greedy(src_tensor, max_len=max_len)
                pred_lists = pred_tensor.cpu().tolist()
                attn_np = attn_tensor.float().cpu().numpy() if attn_tensor is not None else None

                for i, (src_text, tgt_text) in enumerate(zip(batch['src_texts'], batch['tgt_texts'])):
                    pred_text = tgt_vocab.decode(pred_lists[i])
                    sources.append(src_text)
                    targets.append(tgt_text)
                    predictions.append(pred_text)
                    if attn_np is not None and len(attention_records) < 16:
                        attention_records.append({
                            'src': src_text,
                            'tgt': tgt_text,
                            'pred': pred_text,
                            'attn': attn_np[i],
                        })
    else:
        for item in test_pairs:
            src_text, tgt_text = item[0], item[1]
            lang_token = item[2] if len(item) >= 3 else None
            src_encoded = src_vocab.encode(src_text, add_sos=False, add_eos=True, lang_token=lang_token)
            src_tensor = torch.tensor([src_encoded], dtype=torch.long, device=device)

            pred_tokens, attn = beam_search_decode(model, src_tensor, beam_width=beam_width, max_len=max_len)
            pred_text = tgt_vocab.decode(pred_tokens)

            sources.append(src_text)
            targets.append(tgt_text)
            predictions.append(pred_text)
            if attn is not None and len(attention_records) < 16:
                attention_records.append({
                    'src': src_text,
                    'tgt': tgt_text,
                    'pred': pred_text,
                    'attn': attn,
                })

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    latency_ms = (elapsed / max(1, len(targets))) * 1000.0
    words_per_sec = len(targets) / max(1e-6, elapsed)

    error_summary = analyze_errors(sources, targets, predictions)
    error_summary['beam_width'] = beam_width
    error_summary['eval_time_s'] = round(elapsed, 2)
    error_summary['latency_ms_per_word'] = round(latency_ms, 3)
    error_summary['words_per_sec'] = round(words_per_sec, 1)

    print(
        f"--> Test Word Acc: {error_summary['word_accuracy_pct']:.2f}% "
        f"({error_summary['exact_correct']}/{error_summary['total_samples']}) | "
        f"CER: {error_summary['cer_pct']:.2f}% | "
        f"Latency: {latency_ms:.2f} ms/word ({words_per_sec:.0f} w/s)"
    )
    return sources, targets, predictions, error_summary, attention_records


def main():
    parser = argparse.ArgumentParser(description="Evaluate Transliteration Model on Test Set")
    parser.add_argument('--checkpoint', type=str, required=True, help="Path to saved model checkpoint (.pt)")
    parser.add_argument('--test_path', type=str, default='dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv')
    parser.add_argument('--aksharantar_root', type=str, default='aksharantar_sampled/aksharantar_sampled')
    parser.add_argument('--beam_width', type=int, default=1, help="1 for Batched Greedy, >1 for Beam Search")
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--save_heatmaps', action='store_true')

    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model, src_vocab, tgt_vocab, cfg, _ = load_model_from_checkpoint(args.checkpoint, device)

    if cfg.get('dataset_type', 'dakshina') == 'aksharantar':
        langs = cfg.get('languages') or ['hin']
        _, _, test_pairs, _ = load_aksharantar_splits(args.aksharantar_root, langs)
    else:
        test_pairs = read_tsv(args.test_path)

    sources, targets, predictions, error_summary, attn_records = evaluate_test_set(
        model=model,
        src_vocab=src_vocab,
        tgt_vocab=tgt_vocab,
        test_pairs=test_pairs,
        beam_width=args.beam_width,
        device=device,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )

    print("\n--- Error & Length-Bucket Analysis ---")
    print(f"Exact Word Accuracy: {error_summary['word_accuracy_pct']:.2f}% | CER: {error_summary['cer_pct']:.2f}% | Mean Edit Dist: {error_summary['mean_edit_distance']:.2f}")
    for bname, bvals in error_summary['length_buckets'].items():
        print(f"  Length {bname:12s}: {bvals['accuracy_pct']:.2f}% ({bvals['correct']}/{bvals['total']})")
    print(f"Error categories: {error_summary['error_breakdown']}")

    arch = cfg.get('arch', 'attention' if cfg.get('use_attention', False) else 'vanilla')
    output_dir = args.output_dir if args.output_dir else f"predictions_{arch}"
    os.makedirs(output_dir, exist_ok=True)

    mode_tag = f"beam{args.beam_width}" if args.beam_width > 1 else "greedy"
    df = pd.DataFrame({
        'Source_English': sources,
        'Target_Native': targets,
        'Predicted_Native': predictions,
        'Is_Correct': [t == p for t, p in zip(targets, predictions)],
    })
    csv_file = os.path.join(output_dir, f"test_predictions_{mode_tag}.csv")
    df.to_csv(csv_file, index=False, encoding='utf-8')

    json_file = os.path.join(output_dir, f"metrics_{mode_tag}.json")
    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(error_summary, f, indent=2)

    print(f"Saved CSV to {csv_file} and metrics to {json_file}")

    print("\n--- First 10 Test Predictions ---")
    for i in range(min(10, len(sources))):
        match = "OK" if targets[i] == predictions[i] else "XX"
        print(f"{i+1:2d}. Input: {sources[i]} | Target: {targets[i]} | Predicted: {predictions[i]} [{match}]")

    if (args.save_heatmaps or getattr(model, 'use_attention', False)) and len(attn_records) >= 9:
        heatmap_path = os.path.join(output_dir, f"attention_grid_3x3_{mode_tag}.png")
        plot_attention_grid(attn_records[:9], save_path=heatmap_path)


if __name__ == '__main__':
    main()
