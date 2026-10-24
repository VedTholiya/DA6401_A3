import matplotlib
matplotlib.use('Agg')  # Headless backend for scripts/Kaggle
import matplotlib.pyplot as plt
import numpy as np
import os

def plot_attention_heatmap(src_word, pred_word, attention_matrix, title=None, save_path=None):
    """
    Plots a single attention heatmap.
    
    src_word: str (English/Latin source word)
    pred_word: str (Devanagari predicted word)
    attention_matrix: 2D array [tgt_len, src_len]
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    
    # Subslice attention matrix to actual word lengths
    attn = attention_matrix[:len(pred_word), :len(src_word)]
    
    cax = ax.matshow(attn, cmap='viridis')
    fig.colorbar(cax)

    # Set up axes
    ax.set_xticks(range(len(src_word)))
    ax.set_yticks(range(len(pred_word)))

    ax.set_xticklabels(list(src_word), fontsize=12)
    ax.set_yticklabels(list(pred_word), fontsize=12)

    ax.set_xlabel("Source Character (Latin)", fontsize=11)
    ax.set_ylabel("Predicted Character (Devanagari)", fontsize=11)
    
    if title:
        ax.set_title(title, fontsize=13, pad=15)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        return save_path
    else:
        return fig


def plot_attention_grid(examples, save_path="attention_grid_3x3.png"):
    """
    Plots a 3x3 grid of attention heatmaps for 9 sample predictions.
    
    examples: list of dicts with keys:
        - 'src': source string
        - 'pred': predicted string
        - 'tgt': target ground truth string
        - 'attn': 2D numpy array [pred_len, src_len]
    """
    fig, axes = plt.subplots(3, 3, figsize=(15, 14))
    axes = axes.flatten()

    for idx, ex in enumerate(examples[:9]):
        ax = axes[idx]
        src_chars = list(ex['src'])
        pred_chars = list(ex['pred'])
        attn = ex['attn'][:len(pred_chars), :len(src_chars)]

        cax = ax.matshow(attn, cmap='viridis', aspect='auto')

        ax.set_xticks(range(len(src_chars)))
        ax.set_yticks(range(len(pred_chars)))

        ax.set_xticklabels(src_chars, fontsize=10)
        ax.set_yticklabels(pred_chars, fontsize=10)

        match = "✓" if ex['pred'] == ex['tgt'] else "✗"
        ax.set_title(f"{ex['src']} → {ex['pred']} ({match})", fontsize=11, pad=10)

    # Turn off unused subplots if fewer than 9 examples
    for idx in range(len(examples), 9):
        axes[idx].axis('off')

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True) if os.path.dirname(save_path) else None
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Attention grid saved to {save_path}")
        return save_path
    return fig
