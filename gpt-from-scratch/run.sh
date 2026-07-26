#!/bin/bash
# Quick-start script — run this at the start of any session
# Usage: ./run.sh [notebook_number]
#   ./run.sh 1   → runs notebook 01
#   ./run.sh 5   → runs notebook 05 (needs PyTorch)
#   ./run.sh     → shows menu

PROJ="/Users/srisaiko.singamaneni/Desktop/projects/gpt-from-scratch"
VENV="$PROJ/.venv/bin/activate"

source "$VENV"

if [ -z "$1" ]; then
    echo ""
    echo "GPT From Scratch — Study Environment"
    echo "======================================"
    echo "  ./run.sh 1   → Backprop from scratch (pure Python)"
    echo "  ./run.sh 2   → Language modeling + cross-entropy"
    echo "  ./run.sh 3   → Attention: Q, K, V, causal mask"
    echo "  ./run.sh 4   → Transformer block + param count"
    echo "  ./run.sh 5   → Build GPT in PyTorch (trains on Shakespeare)"
    echo "  ./run.sh n   → Train nanoGPT (Karpathy's full version)"
    echo ""
    echo "Python: $(python --version)"
    python -c "import torch; print('PyTorch:', torch.__version__)"
    echo ""
    exit 0
fi

case "$1" in
  1) python "$PROJ/notebooks/01_backprop_from_scratch.py" ;;
  2) python "$PROJ/notebooks/02_language_modeling.py" ;;
  3) python "$PROJ/notebooks/03_attention.py" ;;
  4) python "$PROJ/notebooks/04_transformer_block.py" ;;
  5) python "$PROJ/notebooks/05_build_your_gpt.py" ;;
  n)
    echo "Training nanoGPT on Shakespeare..."
    echo "Press Ctrl+C to stop at any point — partial training is fine."
    cd "$PROJ/repos/nanoGPT"
    python train.py config/train_shakespeare_char.py \
      --device=cpu --compile=False \
      --eval_iters=20 --log_interval=100 \
      --block_size=256 --batch_size=4 \
      --n_layer=4 --n_head=4 --n_embd=128 \
      --max_iters=2000 --lr_decay_iters=2000 \
      --dropout=0.0
    ;;
  *) echo "Unknown option: $1. Use 1-5 or n." ;;
esac
