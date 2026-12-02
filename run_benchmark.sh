#!/usr/bin/env bash
set -euo pipefail

# One-command ROCm / CUDA benchmark launcher (designed to run inside `tmux`)
# Usage:
#   tmux new -s bench
#   bash run_benchmark.sh
#
# Optional extra multilingual run (after Hindi Dakshina finishes):
#   python benchmark.py --dataset_type aksharantar --languages hin,mar,guj,ben,tam --epochs 12 --batch_size 256 --output_dir results_multilingual

echo "=== GPU & PyTorch Environment Check ==="
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA/ROCm available:', torch.cuda.is_available(), '| Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU', '| bf16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"

echo ""
echo "=== Stage 1: Controlled 6-Model Dakshina Hindi Benchmark (Vanilla, Attention, Transformer [Sin+RoPE], xLSTM [Hybrid+mLSTM]) ==="
python benchmark.py \
  --dataset_type dakshina \
  --epochs 20 \
  --batch_size 128 \
  --beam_width 3 \
  --include_ablations \
  --skip_existing \
  --output_dir results_dakshina_hi

echo ""
echo "=== Benchmark Complete! Results saved in results_dakshina_hi/ ==="
cat results_dakshina_hi/benchmark_summary.md
