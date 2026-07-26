# ============================================================
# NOTEBOOK 4: Full Transformer Block + GPT Assembly
# Goal: Put it all together. One block, then stack N of them.
# Prereq: Notebooks 1–3.
# ============================================================
#
# Run: source ../.venv/bin/activate && python 04_transformer_block.py
# Better: run with PyTorch (uncomment the torch sections at the bottom)

import math, random
random.seed(0)

# ── SECTION 1: One Transformer Block ─────────────────────────
#
# Each block does exactly two things:
#
#   x = x + MultiHeadAttention(LayerNorm(x))    # "communicate"
#   x = x + FFN(LayerNorm(x))                   # "think"
#
# The x + ... is the RESIDUAL CONNECTION.
# The LayerNorm before each sub-layer is called "Pre-Norm" (modern GPTs).
# The original paper did Post-Norm (LN after), but Pre-Norm trains more stably.
#
# WHY residual connections?
#   Without them: ∂Loss/∂x_0 = ∂Loss/∂x_N * (giant product of Jacobians)
#   Products of matrices → gradients vanish or explode exponentially.
#   With residual: ∂Loss/∂x = ∂Loss/∂(x+sub(x)) = 1 + ∂sub/∂x
#   The "1" provides a DIRECT gradient highway from output to input.
#   This is why you can train 96-layer GPT-3 but not 96-layer vanilla MLP.
#
# WHY FFN after attention?
#   Attention does ROUTING: moves information between positions.
#   FFN does COMPUTATION: transforms each position independently.
#   Think: attention = "gather what you need", FFN = "process what you gathered".
#   FFN is 4x wider than d_model: d_model → 4*d_model → d_model (ReLU/GELU in between).


# ── SECTION 2: GELU activation (used in GPT-2/3) ─────────────
# ReLU: max(0, x) — hard cutoff at 0
# GELU: x * Φ(x) where Φ is the Gaussian CDF
# Approx: GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x^3)))
#
# WHY GELU over ReLU?
# ReLU: dead neurons (x<0 → gradient=0 forever)
# GELU: smooth, slightly negative for small negative x → neurons don't die

def gelu(x):
    return 0.5 * x * (1 + math.tanh(math.sqrt(2/math.pi) * (x + 0.044715 * x**3)))

# Compare ReLU vs GELU
print("x     | ReLU  | GELU")
print("-" * 30)
for x in [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]:
    relu = max(0, x)
    print(f"{x:+.1f}  | {relu:+.4f} | {gelu(x):+.4f}")
# Notice GELU has small but nonzero gradient even for negative x.


# ── SECTION 3: Feed-Forward Network ───────────────────────────
# FFN(x) = W_2 * GELU(W_1 * x + b_1) + b_2
# Shapes: [d_model] → [4*d_model] → [d_model]
# Applied INDEPENDENTLY to each position (no communication across positions).

def randn_vec(n, scale=0.02):
    return [random.gauss(0, scale) for _ in range(n)]

def randn_mat(rows, cols, scale=0.02):
    return [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]

def matvec(M, v):
    return [sum(M[i][j]*v[j] for j in range(len(v))) for i in range(len(M))]

def add_vecs(a, b):
    return [a[i]+b[i] for i in range(len(a))]

def ffn(x, W1, b1, W2, b2):
    h = [gelu(xi) for xi in add_vecs(matvec(W1, x), b1)]  # [4*d_model]
    return add_vecs(matvec(W2, h), b2)                      # [d_model]

d_model = 8
d_ff = 4 * d_model   # 32

W1 = randn_mat(d_ff, d_model)
b1 = randn_vec(d_ff)
W2 = randn_mat(d_model, d_ff)
b2 = randn_vec(d_model)

x = randn_vec(d_model)
out = ffn(x, W1, b1, W2, b2)
print(f"\nFFN: input dim={len(x)}, output dim={len(out)} (same shape)")
print(f"Input:  {[f'{v:.3f}' for v in x]}")
print(f"Output: {[f'{v:.3f}' for v in out]}")


# ── SECTION 4: GPT parameter count (understand the scale) ─────
#
# GPT-2 Small hyperparams: n_layer=12, n_head=12, d_model=768
# Let's count parameters for each component:

def count_gpt_params(n_layer, n_head, d_model, vocab_size, context_len):
    d_k = d_model // n_head
    d_ff = 4 * d_model

    # Token embedding table
    token_emb = vocab_size * d_model

    # Positional embedding (GPT-2 uses learned, not sinusoidal)
    pos_emb = context_len * d_model

    per_layer = 0
    # Multi-head attention: W_Q, W_K, W_V, W_O + biases
    per_layer += 4 * (d_model * d_model)   # 4 projection matrices
    per_layer += 4 * d_model               # biases
    # Layer norms (2 per block): each has gamma + beta
    per_layer += 2 * 2 * d_model
    # FFN: W1, b1, W2, b2
    per_layer += d_model * d_ff + d_ff     # W1 + b1
    per_layer += d_ff * d_model + d_model  # W2 + b2

    # Final layer norm + unembedding head
    final_ln = 2 * d_model
    lm_head = d_model * vocab_size  # often tied with token_emb

    total = token_emb + pos_emb + n_layer * per_layer + final_ln + lm_head

    print(f"\nGPT parameter breakdown:")
    print(f"  Token embeddings:    {token_emb:>12,}")
    print(f"  Positional embeddings:{pos_emb:>11,}")
    print(f"  Per transformer layer:{per_layer:>11,} × {n_layer} layers = {n_layer*per_layer:,}")
    print(f"  Final LN + LM head:  {final_ln + lm_head:>12,}")
    print(f"  {'─'*40}")
    print(f"  TOTAL:               {total:>12,} ({total/1e6:.1f}M)")
    return total

count_gpt_params(n_layer=12, n_head=12, d_model=768, vocab_size=50257, context_len=1024)
# Should be ~117M for GPT-2 Small

count_gpt_params(n_layer=96, n_head=96, d_model=12288, vocab_size=50257, context_len=2048)
# GPT-3: ~175B

# Key insight: most params are in FFN layers (4*d_model width),
# not attention. Attention is relatively cheap — it's the FFN that scales.


# ── SECTION 5: The full GPT forward pass in pseudocode ────────
#
# def gpt_forward(token_ids):
#     # token_ids: [B, T] integers
#
#     # 1. Embed
#     x = token_emb[token_ids]          # [B, T, d_model]
#     x = x + pos_emb[0:T]              # add positional encoding
#
#     # 2. N transformer blocks
#     for block in blocks:
#         # --- Attention sub-layer ---
#         x = x + block.attn(block.ln1(x))   # Pre-Norm + residual
#         # --- FFN sub-layer ---
#         x = x + block.ffn(block.ln2(x))    # Pre-Norm + residual
#
#     # 3. Final layer norm
#     x = final_ln(x)                   # [B, T, d_model]
#
#     # 4. Project to vocab (language model head)
#     logits = x @ token_emb.T          # [B, T, vocab_size]
#     # (weight tying: same matrix as step 1, transposed)
#
#     # 5. Loss (during training)
#     loss = cross_entropy(logits[:, :-1, :], token_ids[:, 1:])
#     # Predict token t+1 from token t — that's the whole training signal.
#
#     return logits, loss


# ── SECTION 6: Verify by reading nanoGPT ─────────────────────
#
# Open: repos/nanoGPT/model.py
#
# Find these classes and map to what you learned:
#   CausalSelfAttention.forward()    → Notebook 3, Section 2
#   MLP.forward()                    → Section 3 above
#   Block.forward()                  → Section 1 above (x = x + attn(ln1(x)))
#   GPT.forward()                    → Section 5 pseudocode above
#
# Lines to specifically understand:
#   att = (q @ k.transpose(-2,-1)) * (1.0/math.sqrt(k.size(-1)))
#         ↑ this is QKᵀ / √d_k
#
#   att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
#         ↑ causal mask
#
#   y = att @ v
#         ↑ weighted sum of values
#
#   x = x + self.attn(self.ln_1(x))
#         ↑ residual + pre-norm


# ── WHAT TO DO NEXT ───────────────────────────────────────────
# 1. Watch videos/06_gpt_from_scratch.mp4 FULLY — pause at each block
# 2. In repos/nanoGPT/, run: python train.py config/train_shakespeare_char.py
#    (trains a tiny GPT on Shakespeare — works offline, data is included)
# 3. Move to 05_build_your_gpt.py — implement GPT in PyTorch from scratch
