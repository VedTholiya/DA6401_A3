import os
import json
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from train import run_training
from test import load_model_from_checkpoint, evaluate_test_set
from src.dataset import read_tsv, load_aksharantar_splits
from src.utils.visualization import plot_attention_grid


def get_benchmark_specs(dataset_type="dakshina", languages=None, epochs=15, batch_size=128, include_ablations=False, bf16=True):
    """
    Parameter-matched (~1.8M-2.6M params) benchmark suite tracing the evolution of sequence models:
      1. Vanilla BiLSTM Seq2Seq (2014)
      2. Attention BiLSTM Seq2Seq - Bahdanau (2015)
      3. Encoder-Decoder Transformer - Sinusoidal + Pre-LN RMSNorm + SwiGLU (2017/Modern)
      4. Encoder-Decoder xLSTM - Hybrid mLSTM + sLSTM (2024)
    Optional ablations (--include_ablations):
      5. Transformer with RoPE self-attention
      6. Pure mLSTM (fully parallel training + O(1) matrix-memory inference)
    """
    base = {
        "dataset_type": dataset_type,
        "languages": languages,
        "epochs": epochs,
        "batch_size": batch_size,
        "bf16": bf16,
        "seed": 42,
        "checkpoint_dir": f"checkpoints/bench_{dataset_type}",
    }

    specs = [
        {
            **base,
            "run_name": "01_vanilla_bilstm",
            "label": "Vanilla BiLSTM (2014)",
            "arch": "vanilla",
            "cell_type": "LSTM",
            "embedding_size": 128,
            "hidden_size": 256,
            "enc_layers": 2,
            "dec_layers": 2,
            "bidirectional": True,
            "dropout": 0.2,
            "optimizer": "adam",
            "learning_rate": 1e-3,
            "lr_schedule": "cosine",
            "warmup_epochs": 0.5,
            "teacher_forcing_ratio": 0.6,
            "scheduled_tf": True,
            "label_smoothing": 0.0,
        },
        {
            **base,
            "run_name": "02_attention_bilstm_bahdanau",
            "label": "BiLSTM + Bahdanau Attn (2015)",
            "arch": "attention",
            "cell_type": "LSTM",
            "attention_type": "bahdanau",
            "embedding_size": 128,
            "hidden_size": 256,
            "enc_layers": 2,
            "dec_layers": 2,
            "bidirectional": True,
            "dropout": 0.2,
            "optimizer": "adam",
            "learning_rate": 1e-3,
            "lr_schedule": "cosine",
            "warmup_epochs": 0.5,
            "teacher_forcing_ratio": 0.6,
            "scheduled_tf": True,
            "label_smoothing": 0.0,
        },
        {
            **base,
            "run_name": "03_transformer_sinusoidal",
            "label": "Transformer Sinusoidal (2017+)",
            "arch": "transformer",
            "d_model": 192,
            "num_heads": 4,
            "enc_layers": 3,
            "dec_layers": 3,
            "pos_encoding": "sinusoidal",
            "dropout": 0.15,
            "optimizer": "adamw",
            "learning_rate": 1.5e-3,
            "weight_decay": 0.01,
            "lr_schedule": "cosine",
            "warmup_epochs": 1.5,
            "label_smoothing": 0.1,
        },
        {
            **base,
            "run_name": "04_xlstm_hybrid",
            "label": "xLSTM Hybrid m+s (2024)",
            "arch": "xlstm",
            "d_model": 160,
            "num_heads": 4,
            "enc_layers": 2,
            "dec_layers": 2,
            "xlstm_variant": "hybrid",
            "bidirectional": True,
            "use_cross_attn": True,
            "dropout": 0.15,
            "optimizer": "adamw",
            "learning_rate": 1.5e-3,
            "weight_decay": 0.01,
            "lr_schedule": "cosine",
            "warmup_epochs": 1.5,
            "label_smoothing": 0.1,
        },
    ]

    if include_ablations:
        specs.extend([
            {
                **base,
                "run_name": "05_transformer_rope",
                "label": "Transformer RoPE (Modern)",
                "arch": "transformer",
                "d_model": 192,
                "num_heads": 4,
                "enc_layers": 3,
                "dec_layers": 3,
                "pos_encoding": "rope",
                "dropout": 0.15,
                "optimizer": "adamw",
                "learning_rate": 1.5e-3,
                "weight_decay": 0.01,
                "lr_schedule": "cosine",
                "warmup_epochs": 1.5,
                "label_smoothing": 0.1,
            },
            {
                **base,
                "run_name": "06_xlstm_mlstm_pure",
                "label": "xLSTM Pure mLSTM (2024)",
                "arch": "xlstm",
                "d_model": 160,
                "num_heads": 4,
                "enc_layers": 2,
                "dec_layers": 2,
                "xlstm_variant": "mlstm",
                "bidirectional": True,
                "use_cross_attn": True,
                "dropout": 0.15,
                "optimizer": "adamw",
                "learning_rate": 1.5e-3,
                "weight_decay": 0.01,
                "lr_schedule": "cosine",
                "warmup_epochs": 1.5,
                "label_smoothing": 0.1,
            },
        ])

    return specs


def plot_benchmark_charts(df, save_path):
    """Generates a publication-ready 3-panel architecture comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))
    labels = df["Model"].tolist()
    x = range(len(labels))

    # Panel 1: Exact Word Accuracy (Greedy vs Beam-3)
    ax = axes[0]
    w = 0.35
    ax.bar([i - w / 2 for i in x], df["Greedy_Acc_%"], width=w, label="Greedy (k=1)", color="#4C72B0")
    if "Beam3_Acc_%" in df.columns and df["Beam3_Acc_%"].notna().any():
        ax.bar([i + w / 2 for i in x], df["Beam3_Acc_%"], width=w, label="Beam (k=3)", color="#DD8452")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel("Exact Word Accuracy (%)")
    ax.set_title("Test Word Accuracy (Greedy vs Beam-3)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # Panel 2: Accuracy by Source Word Length (exposes bottleneck!)
    ax = axes[1]
    buckets = ["Short_Acc_%", "Medium_Acc_%", "Long_Acc_%"]
    bucket_names = ["Short (<=5)", "Medium (6-10)", "Long (>10)"]
    for _, row in df.iterrows():
        ax.plot(bucket_names, [row[b] for b in buckets], marker="o", linewidth=2, label=row["Model"])
    ax.set_ylabel("Exact Word Accuracy (%)")
    ax.set_title("Generalization Across Word Lengths")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Panel 3: Speed vs Accuracy (Greedy Inference Throughput vs Accuracy)
    ax = axes[2]
    ax.scatter(df["Greedy_Latency_ms"], df["Greedy_Acc_%"], s=140, c="#55A868", edgecolors="black", zorder=3)
    for _, row in df.iterrows():
        ax.annotate(
            row["Model"],
            (row["Greedy_Latency_ms"], row["Greedy_Acc_%"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_xlabel("Greedy Inference Latency (ms / word)")
    ax.set_ylabel("Test Word Accuracy (%)")
    ax.set_title("Accuracy vs. Inference Latency")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved benchmark comparison chart to {save_path}")


def write_markdown_report(df, save_path, device_name, dataset_desc):
    lines = [
        f"# Architecture Benchmark Report — `{dataset_desc}`",
        "",
        f"- **Hardware:** `{device_name}`",
        f"- **Decoding:** Batched Greedy (`k=1`) & Unified Beam Search (`k=3`, Wu et al. length penalty `alpha=0.6`)",
        "",
        "## Summary Table",
        "",
        "| Model | Params | Best Val Acc (%) | Greedy Test Acc (%) | Beam-3 Test Acc (%) | CER (%) | Short (<=5) | Medium (6-10) | Long (>10) | Avg Epoch (s) | Greedy Latency (ms/w) | Peak VRAM (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in df.iterrows():
        beam_str = f"{r['Beam3_Acc_%']:.2f}" if pd.notna(r.get("Beam3_Acc_%")) else "—"
        lines.append(
            f"| {r['Model']} | {int(r['Params']):,} | {r['Best_Val_Acc_%']:.2f} | "
            f"{r['Greedy_Acc_%']:.2f} | {beam_str} | {r['CER_%']:.2f} | "
            f"{r['Short_Acc_%']:.2f}% | {r['Medium_Acc_%']:.2f}% | {r['Long_Acc_%']:.2f}% | "
            f"{r['Avg_Epoch_s']:.1f} | {r['Greedy_Latency_ms']:.3f} | {r['Peak_VRAM_MB']:.0f} |"
        )

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved markdown benchmark report to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Controlled Multi-Architecture Transliteration Benchmark")
    parser.add_argument("--dataset_type", type=str, default="dakshina", choices=["dakshina", "aksharantar"])
    parser.add_argument("--languages", type=str, default="hin", help="Comma-separated Aksharantar language codes")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--beam_width", type=int, default=3)
    parser.add_argument("--beam_max_samples", type=int, default=None, help="Optional cap on beam-search test samples to save time")
    parser.add_argument("--max_train_samples", type=int, default=None, help="Smoke-test cap on training samples")
    parser.add_argument("--max_dev_samples", type=int, default=None, help="Smoke-test cap on dev samples")
    parser.add_argument("--max_test_samples", type=int, default=None, help="Smoke-test cap on test samples")
    parser.add_argument("--include_ablations", action="store_true", help="Also run Transformer-RoPE and pure mLSTM ablations")
    parser.add_argument("--no_bf16", action="store_true")
    parser.add_argument("--skip_existing", action="store_true", help="Skip training if checkpoints/<run>/best.pt already exists")
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    use_bf16 = (not args.no_bf16) and device.type == "cuda" and torch.cuda.is_bf16_supported()

    langs = [x.strip() for x in args.languages.split(",") if x.strip()]
    specs = get_benchmark_specs(
        dataset_type=args.dataset_type,
        languages=langs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        include_ablations=args.include_ablations,
        bf16=use_bf16,
    )

    if args.dataset_type == "aksharantar":
        _, _, test_pairs, _ = load_aksharantar_splits("aksharantar_sampled/aksharantar_sampled", langs)
        dataset_desc = f"Aksharantar ({','.join(langs)})"
    else:
        test_pairs = read_tsv("dakshina_dataset_v1.0/dakshina_dataset_v1.0/hi/lexicons/hi.translit.sampled.test.tsv")
        dataset_desc = "Dakshina Hindi (hi)"

    os.makedirs(args.output_dir, exist_ok=True)
    rows = []

    for spec in specs:
        if args.max_train_samples is not None:
            spec["max_train_samples"] = args.max_train_samples
        if args.max_dev_samples is not None:
            spec["max_dev_samples"] = args.max_dev_samples

        run_dir = os.path.join(spec["checkpoint_dir"], spec["run_name"])
        best_ckpt = os.path.join(run_dir, "best.pt")
        summary_file = os.path.join(run_dir, "train_summary.json")

        print("\n" + "=" * 72)
        print(f"BENCHMARK MODEL: {spec['label']} ({spec['run_name']})")
        print("=" * 72)

        if args.skip_existing and os.path.exists(best_ckpt) and os.path.exists(summary_file):
            print(f"Skipping training — found existing checkpoint {best_ckpt}")
            with open(summary_file, "r", encoding="utf-8") as f:
                train_summary = json.load(f)
        else:
            spec["resume"] = True
            _, train_summary = run_training(spec)

        # Load best checkpoint and evaluate Greedy + Beam
        model, src_vocab, tgt_vocab, _, ckpt = load_model_from_checkpoint(best_ckpt, device)

        sources, targets, greedy_preds, greedy_stats, attn_records = evaluate_test_set(
            model=model,
            src_vocab=src_vocab,
            tgt_vocab=tgt_vocab,
            test_pairs=test_pairs,
            beam_width=1,
            device=device,
            batch_size=args.batch_size,
            max_samples=args.max_test_samples,
        )

        # Save greedy predictions & 3x3 heatmaps
        pred_dir = os.path.join(args.output_dir, spec["run_name"])
        os.makedirs(pred_dir, exist_ok=True)
        pd.DataFrame({
            "Source": sources,
            "Target": targets,
            "Predicted_Greedy": greedy_preds,
            "Is_Correct": [t == p for t, p in zip(targets, greedy_preds)],
        }).to_csv(os.path.join(pred_dir, "predictions_greedy.csv"), index=False, encoding="utf-8")

        if len(attn_records) >= 9:
            plot_attention_grid(attn_records[:9], save_path=os.path.join(pred_dir, "attention_grid_3x3.png"))

        beam_acc = None
        if args.beam_width > 1:
            b_cap = args.beam_max_samples or args.max_test_samples
            _, _, _, beam_stats, _ = evaluate_test_set(
                model=model,
                src_vocab=src_vocab,
                tgt_vocab=tgt_vocab,
                test_pairs=test_pairs,
                beam_width=args.beam_width,
                device=device,
                max_samples=b_cap,
            )
            beam_acc = beam_stats["word_accuracy_pct"]

        lb = greedy_stats["length_buckets"]
        rows.append({
            "Model": spec["label"],
            "Run": spec["run_name"],
            "Arch": spec["arch"],
            "Params": train_summary["total_params"],
            "Best_Val_Acc_%": train_summary["best_val_word_acc"],
            "Greedy_Acc_%": greedy_stats["word_accuracy_pct"],
            "Beam3_Acc_%": beam_acc,
            "CER_%": greedy_stats["cer_pct"],
            "Mean_Edit_Dist": greedy_stats["mean_edit_distance"],
            "Short_Acc_%": lb["short_<=5"]["accuracy_pct"],
            "Medium_Acc_%": lb["medium_6_10"]["accuracy_pct"],
            "Long_Acc_%": lb["long_>10"]["accuracy_pct"],
            "Avg_Epoch_s": train_summary["avg_epoch_time_s"],
            "Greedy_Latency_ms": greedy_stats["latency_ms_per_word"],
            "Peak_VRAM_MB": train_summary["peak_vram_mb"],
        })

        # Write incremental results after each model so partial runs are never lost!
        df_so_far = pd.DataFrame(rows)
        df_so_far.to_csv(os.path.join(args.output_dir, "benchmark_summary.csv"), index=False)
        write_markdown_report(df_so_far, os.path.join(args.output_dir, "benchmark_summary.md"), device_name, dataset_desc)

    df_final = pd.DataFrame(rows)
    plot_benchmark_charts(df_final, os.path.join(args.output_dir, "benchmark_comparison.png"))
    print("\n=== FINAL BENCHMARK SUMMARY ===")
    print(df_final.to_string(index=False))


if __name__ == "__main__":
    main()
