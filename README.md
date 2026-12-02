# DA6401: Deep Learning Assignment 3 — Transliteration System

An end-to-end, modular Sequence-to-Sequence (Seq2Seq) neural transliteration system built with PyTorch and tracked using Weights & Biases (W&B). The model maps Romanized Latin strings (e.g., `ghar`, `kitab`) to their corresponding Devanagari Hindi script (e.g., `घर`, `किताब`) using the Google Dakshina dataset.

---

## 📑 Table of Contents
1. [Repository Structure](#-repository-structure)
2. [Question 1: Theoretical Analysis](#-question-1-theoretical-analysis)
3. [Architecture Overview](#-architecture-overview)
4. [Kaggle & Local Execution](#-kaggle--local-execution)
5. [W&B Sweeps & Hyperparameter Optimization](#-wb-sweeps--hyperparameter-optimization)
6. [Evaluation & Real Beam Search](#-evaluation--real-beam-search)
7. [Attention Visualizations & Error Analysis](#-attention-visualizations--error-analysis)

---

## 📂 Repository Structure

```text
DA6401_A3/
├── dakshina_dataset_v1.0/         # Google Dakshina dataset (Hindi lexicons)
├── aksharantar_sampled/           # AI4Bharat Aksharantar dataset (19+ Indic languages)
├── src/                           # Clean modular PyTorch library (CUDA & AMD ROCm ready)
│   ├── dataset.py                 # CharVocab, Dakshina TSV & multilingual Aksharantar CSV loaders
│   ├── models/
│   │   ├── encoder.py             # Multi-layer RNN/GRU/LSTM (Uni & Bidirectional)
│   │   ├── attention.py           # Bahdanau (Additive) & Luong (Multiplicative) heads
│   │   ├── decoder.py             # Unified recurrent decoder (Vanilla & Attention)
│   │   ├── seq2seq.py             # Recurrent Seq2Seq orchestrator + unified decode interface
│   │   ├── transformer.py         # From-scratch Encoder-Decoder Transformer (RMSNorm, SwiGLU, Sinusoidal/RoPE, KV-cache)
│   │   └── xlstm.py               # From-scratch pure-PyTorch xLSTM (sLSTM + parallel/O(1)-recurrent mLSTM)
│   └── utils/
│       ├── beam_search.py         # Unified Beam Search with length normalization across all 4 families
│       ├── metrics.py             # Exact word accuracy, CER, length-bucketed accuracy & phonetic error analysis
│       └── visualization.py       # Matplotlib attention heatmaps & 3x3 test grids
├── train.py                       # Unified CLI trainer (bf16, warmup+cosine LR, --resume checkpoints)
├── test.py                        # Batched Greedy & Beam Search evaluation, CSV/JSON export, & heatmaps
├── benchmark.py                   # Parameter-matched 4-architecture (+ ablations) benchmark & chart generator
├── run_benchmark.sh               # One-command tmux/ROCm/CUDA benchmark launcher
├── sweep.py                       # W&B Bayesian Sweep orchestrator (Q2 & Q5)
├── tests/smoke_test.py            # Mathematical equivalence (mLSTM/sLSTM/KV-cache) & shape verification
├── kaggle_runner.ipynb            # Kaggle master runner notebook
├── requirements.txt               # Dependencies
└── archive/                       # Archived legacy scripts & past iterations
```

---

## 📐 Question 1: Theoretical Analysis

Given:
- Input embedding size: $m$
- Encoder & Decoder layers: $1$ each
- Hidden cell state dimension: $k$
- Sequence length: $T$ (equal for source and target)
- Vocabulary size: $V$ (equal for source and target)

### 1. Parameter Counts

#### Embedding Layers
- Source Embedding: $V \times m$
- Target Embedding: $V \times m$
- **Total Embedding Parameters:** $2mV$

#### Output Projection Layer (Decoder)
- Output Linear: $(k \times V) + V$ (weights + bias)

#### Recurrent Cell Parameters

| Cell Type | Encoder Parameters | Decoder Parameters (with Output Layer) | Total Network Parameters |
| :--- | :--- | :--- | :--- |
| **Vanilla RNN** | $k \cdot m + k^2 + k$ | $(k \cdot m + k^2 + k) + (k \cdot V + V)$ | $2mV + 2(km + k^2 + k) + kV + V$ |
| **GRU** | $3(km + k^2 + k)$ | $3(km + k^2 + k) + (k \cdot V + V)$ | $2mV + 6(km + k^2 + k) + kV + V$ |
| **LSTM** | $4(km + k^2 + k)$ | $4(km + k^2 + k) + (k \cdot V + V)$ | $2mV + 8(km + k^2 + k) + kV + V$ |

---

### 2. Computational Complexity (FLOPs per sequence of length $T$)

At each time-step $t \in [1, T]$:
- **Matrix-vector product** of shape $(R \times C) \cdot (C \times 1)$ requires $2RC$ FLOPs ($RC$ multiplies + $RC$ adds).

| Cell Type | Computations per Step (Encoder) | Computations per Step (Decoder) | Total FLOPs for Sequence $T$ |
| :--- | :--- | :--- | :--- |
| **Vanilla RNN** | $2(km + k^2) + k$ | $2(km + k^2) + k + 2kV$ | $T \cdot [4(km + k^2) + 2k + 2kV]$ |
| **GRU** | $6(km + k^2) + 3k$ | $6(km + k^2) + 3k + 2kV$ | $T \cdot [12(km + k^2) + 6k + 2kV]$ |
| **LSTM** | $8(km + k^2) + 4k$ | $8(km + k^2) + 4k + 2kV$ | $T \cdot [16(km + k^2) + 8k + 2kV]$ |

---

## 🚀 Kaggle & Local Execution

### 1. Running on Kaggle (Recommended)
1. Open a new Kaggle Notebook and enable GPU acceleration (**T4 x2** or **P100**).
2. Clone this repository:
   ```bash
   !git clone https://github.com/VedTholiya/DA6401_A3.git
   %cd DA6401_A3
   !pip install -r requirements.txt -q
   ```
3. Run the interactive workflow in [`kaggle_runner.ipynb`](kaggle_runner.ipynb).

### 2. Standalone Training CLI
Train a Vanilla or Attention model with full control over hyperparameters:

```bash
# Train Vanilla LSTM Seq2Seq
python train.py \
    --cell_type LSTM \
    --enc_layers 2 \
    --dec_layers 2 \
    --hidden_size 256 \
    --embedding_size 128 \
    --batch_size 64 \
    --epochs 10 \
    --use_wandb

# Train Attention Seq2Seq (Bahdanau)
python train.py \
    --use_attention \
    --attention_type bahdanau \
    --cell_type LSTM \
    --enc_layers 1 \
    --dec_layers 1 \
    --hidden_size 256 \
    --embedding_size 128 \
    --scheduled_tf \
    --epochs 10 \
    --use_wandb
```

---

## 📊 W&B Sweeps & Hyperparameter Optimization

Bayesian hyperparameter sweeps are configured in [`sweep.py`](sweep.py):

```bash
# Launch Vanilla Seq2Seq Sweep (Question 2) - 25 runs
python sweep.py --type vanilla --project da6401-transliteration-v2 --count 25

# Launch Attention Seq2Seq Sweep (Question 5) - 20 runs
python sweep.py --type attention --project da6401-transliteration-v2 --count 20
```

### Key Swept Hyperparameters:
- `embedding_size`: 32, 64, 128, 256
- `hidden_size`: 64, 128, 256, 512
- `cell_type`: RNN, GRU, LSTM
- `enc_layers` & `dec_layers`: 1, 2, 3
- `bidirectional`: True, False
- `dropout`: 0.1, 0.2, 0.3, 0.4
- `learning_rate`: 0.001, 0.0005, 0.0001
- `optimizer`: Adam, NAdam
- `attention_type`: Bahdanau, Luong

---

## 🔍 Evaluation & Real Beam Search

Evaluate best checkpoints on the held-out test set (`hi.translit.sampled.test.tsv`):

```bash
# Greedy Search Evaluation (Beam Width = 1)
python test.py \
    --checkpoint checkpoints/best_model_attn_LSTM.pt \
    --beam_width 1 \
    --output_dir predictions_attention \
    --save_heatmaps

# True Beam Search Evaluation (Beam Width = 3 with Length Penalty)
python test.py \
    --checkpoint checkpoints/best_model_attn_LSTM.pt \
    --beam_width 3 \
    --output_dir predictions_attention
```

### True Beam Search with Length Penalty:
At each decoding step $t$, the decoder expands the top-$K$ candidate hypotheses and normalizes scores using:
$$\text{Score}(Y) = \frac{\sum_{t=1}^{|Y|} \log P(y_t \mid y_{<t}, X)}{\left( \frac{5 + |Y|}{6} \right)^\alpha}$$
where $\alpha = 0.6$. This prevents bias towards prematurely short predictions and resolves character ambiguity.

---

## 🔬 Attention Visualizations & Error Analysis

### 3x3 Attention Heatmap Grid
When running `test.py --save_heatmaps`, a publication-quality $3 \times 3$ attention heatmap grid is saved to `predictions_attention/attention_grid_3x3.png`:
- **Diagonal Alignment:** Direct 1-to-1 character mapping (e.g., `k` $\to$ `क`).
- **Off-Diagonal Activations:** Handled properly during vowel lengthening and matra insertions.
- **Diffuse Attention on `<EOS>`:** Shows the model pools over the entire word representation to confirm completion.

### Error Analysis & Linguistic Insights
The test script automatically classifies prediction errors into phonetic categories:
1. **Vowel Length & Matra Ambiguity:** Common confusion between short vs. long vowels (`ि` vs `ी`, `ु` vs `ू`).
2. **Nasalization:** Anusvara (`ं`) misplacement.
3. **Schwa Deletion:** Handling implicit vs. explicit final vowels (`a` ending).
4. **Attention vs. Vanilla:** Attention eliminates the long-distance information bottleneck, correctly generating multisyllabic endings (e.g. `ghumakkadi` $\to$ `घुमक्कड़ी`).

---

## 🏆 Full Architectural Benchmark (LSTM → Attention → Transformer → xLSTM)

This repository includes parameter-matched (~2M params) pure-PyTorch implementations of four eras of sequence modeling, compatible with both **NVIDIA CUDA** and **AMD ROCm (`bf16`)**:

1. **Vanilla BiLSTM Seq2Seq (2014)** — fixed context vector baseline
2. **BiLSTM + Bahdanau Attention (2015)** — dynamic additive alignment
3. **From-Scratch Encoder-Decoder Transformer (2017+)** — Pre-LN RMSNorm, SwiGLU FFN, Sinusoidal / RoPE positional encoding, KV-cached autoregressive decoding
4. **From-Scratch xLSTM (2024)** — sLSTM (exponential gating + log-space stabilizer) & mLSTM (matrix memory with mathematically equivalent parallel training and $O(1)$ recurrent inference)

### Quick Verification & One-Command Benchmark (CUDA or AMD ROCm)

```bash
# 1. Verify math equivalence (mLSTM parallel==recurrent, Transformer KV-cache==parallel) & shapes
python tests/smoke_test.py

# 2. Run inside tmux so disconnects never kill training
tmux new -s bench
bash run_benchmark.sh

# 3. Optional: Run a harder 5-language multilingual Indic benchmark (Aksharantar)
python benchmark.py \
  --dataset_type aksharantar \
  --languages hin,mar,guj,ben,tam \
  --epochs 12 \
  --batch_size 256 \
  --beam_width 3 \
  --output_dir results_multilingual
```
