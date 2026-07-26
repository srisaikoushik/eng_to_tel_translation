# GPT From Scratch — Study Guide
*Offline. Pure math. Build everything.*

---

## The Stack (do in order)

```
Backprop → Language Modeling → Attention → Transformer → Build GPT
```

Each layer makes the next one obvious. Don't skip.

---

## Folder Structure

```
gpt-from-scratch/
├── START_HERE.md          ← you are here
├── notebooks/
│   ├── 01_backprop_from_scratch.py    ← chain rule, build autograd
│   ├── 02_language_modeling.py        ← bigrams, cross-entropy, tokenization
│   ├── 03_attention.py                ← QKV, causal mask, multi-head, positional encoding
│   ├── 04_transformer_block.py        ← GELU, FFN, residuals, parameter count
│   └── 05_build_your_gpt.py           ← full GPT in PyTorch, trains on Shakespeare
├── videos/
│   ├── 01_micrograd_backprop.mp4
│   ├── 02_makemore_bigram.mp4
│   ├── 03_makemore_mlp.mp4
│   ├── 04_makemore_batchnorm.mp4
│   ├── 05_makemore_wavenet.mp4
│   ├── 06_gpt_from_scratch.mp4        ← THE video, watch after notebook 04
│   └── 07_tokenization.mp4
├── papers/
│   ├── 01_attention_is_all_you_need.pdf   ← Read Section 3 only (2 pages)
│   ├── 02_gpt1_openai.pdf
│   ├── 03_gpt2_openai.pdf
│   ├── 04_gpt3.pdf
│   ├── 05_bert.pdf                        ← contrast: bidirectional vs causal
│   ├── 06_resnet_residuals.pdf            ← WHY residual connections work
│   ├── 07_layer_norm.pdf
│   ├── 08_adam_optimizer.pdf
│   └── 09_dropout.pdf
├── repos/
│   ├── micrograd/    ← Karpathy's autograd engine (150 lines)
│   ├── makemore/     ← character-level language models
│   ├── nanoGPT/      ← clean GPT implementation, trains on Shakespeare offline
│   └── llm.c/        ← GPT in pure C (read after you understand PyTorch version)
└── notes/            ← your notes go here
```

---

## Flight Schedule (9–14 hrs)

### Hour 1–2: Backprop
- Run `notebooks/01_backprop_from_scratch.py` section by section
- Goal: implement `Value` class without looking at micrograd
- Check: your gradients must match numerical gradients exactly
- Then: watch `videos/01_micrograd_backprop.mp4`
- Then: open `repos/micrograd/micrograd/engine.py` — compare to yours

### Hour 3–4: Language Modeling
- Run `notebooks/02_language_modeling.py`
- Key insight to internalize: loss = -log(P(correct_token)), and log(V) is your baseline
- Watch `videos/02_makemore_bigram.mp4`

### Hour 5–6: Attention (the heart of it)
- Run `notebooks/03_attention.py` step by step
- Draw the [T×T] attention matrix on paper. Trace what happens with the causal mask.
- Read `papers/01_attention_is_all_you_need.pdf` — Section 3 only (pages 3-4)
- Watch `videos/06_gpt_from_scratch.mp4` — pause constantly, ~2.5 hrs total

### Hour 7–8: Full Transformer
- Run `notebooks/04_transformer_block.py`
- Compute GPT-2 params by hand before running the counter
- Open `repos/nanoGPT/model.py` — map every class to what you built

### Hour 9–10 (if long flight): Build Your GPT
- Activate venv: `source .venv/bin/activate`
- Try running `notebooks/05_build_your_gpt.py` — it will train a tiny model
- For real Shakespeare: `cd repos/nanoGPT/data/shakespeare_char && python prepare.py`
- Then run `python notebooks/05_build_your_gpt.py`

---

## The Math in One Page

### Softmax
```
softmax(x_i) = exp(x_i) / Σ exp(x_j)
```
Converts any vector to probabilities (sum=1). Differentiable argmax.

### Cross-Entropy Loss
```
L = -log P(correct_token)
```
0 when certain and right. log(V) ≈ 4.2 for V=65 chars when totally random.

### Attention
```
Attention(Q, K, V) = softmax( QKᵀ / √d_k ) · V

Q = X·W_Q    "what am I looking for?"
K = X·W_K    "what do I contain?"
V = X·W_V    "what do I give if selected?"
```
The causal mask sets upper triangle to -∞ before softmax (no future peeking).

### Transformer Block
```
x = x + MultiHeadAttn(LayerNorm(x))   # communicate
x = x + FFN(LayerNorm(x))             # think
```
The `x +` is the residual connection — gradient highway through N layers.

### Positional Encoding (sinusoidal = Fourier)
```
PE(pos, 2i)   = sin(pos / 10000^(2i/d))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
```
Each position has a unique frequency fingerprint across all dimensions.

---

## How to Run (offline)

```bash
# Activate the Python environment (PyTorch installed here)
cd /Users/srisaiko.singamaneni/Desktop/projects/gpt-from-scratch
source .venv/bin/activate

# Run any notebook
python notebooks/01_backprop_from_scratch.py

# Shakespeare data prep (run once)
cd repos/nanoGPT/data/shakespeare_char
python prepare.py    # creates train.bin and val.bin

# Train nanoGPT (Karpathy's version, more optimized)
cd repos/nanoGPT
python train.py config/train_shakespeare_char.py

# Generate from trained model
python sample.py --out_dir=out-shakespeare-char
```

---

## Key Questions to Answer By End of Flight

1. Why does dividing by √d_k matter? What breaks without it?
2. Why does the residual connection enable training 96 layers?
3. Why is FFN 4x wider than d_model? What is it doing that attention isn't?
4. Why is weight tying (lm_head.weight = token_emb.weight) a good idea?
5. What's the difference between GPT (causal) and BERT (bidirectional)? When do you want each?
6. If you double d_model, how much do parameters increase? (Roughly quadratic — why?)

---

## Papers: What to Read vs Skim

| Paper | What to Read |
|---|---|
| Attention is All You Need | Section 3.1–3.3 (attention formula) + Fig 1+2 |
| GPT-2 | Section 2 (model) — 1 page |
| GPT-3 | Table 1 (model sizes) + Section 2 |
| ResNet | Section 2 (residual learning) — understand WHY |
| Layer Norm | Section 2 (the formula and motivation) |
| Adam | Section 2 (the update rule) |

Skip: related work, experiments, appendices (first pass).

---

## After the Flight: What to Build

1. **Add exp() and log() to your Value class** — needed for softmax backprop
2. **Implement backprop through softmax** — harder than it looks
3. **Train on your own text** — replace Shakespeare with anything
4. **Implement your own BPE tokenizer** — extends notebook 02
5. **Read llm.c** — the same GPT in 1000 lines of C, no framework
