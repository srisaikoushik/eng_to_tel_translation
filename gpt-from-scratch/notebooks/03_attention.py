# ============================================================
# NOTEBOOK 3: Attention — The Core Idea
# Goal: Derive and implement Attention(Q,K,V) from scratch.
# Prereq: Notebooks 1+2. You know gradients and cross-entropy.
# ============================================================
#
# Run: source ../.venv/bin/activate && python 03_attention.py

import math
import random

random.seed(42)

def randn(rows, cols, scale=0.02):
    return [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]

def matmul(A, B):
    r, k = len(A), len(A[0])
    k2, c = len(B), len(B[0])
    assert k == k2
    return [[sum(A[i][p]*B[p][j] for p in range(k)) for j in range(c)] for i in range(r)]

def transpose(A):
    return [[A[j][i] for j in range(len(A))] for i in range(len(A[0]))]

def softmax_rows(M):
    result = []
    for row in M:
        m = max(row)
        exps = [math.exp(x - m) for x in row]
        s = sum(exps)
        result.append([e/s for e in exps])
    return result

def add_matrices(A, B):
    return [[A[i][j]+B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def print_matrix(M, name, decimals=3):
    print(f"\n{name} [{len(M)}x{len(M[0])}]:")
    for row in M:
        print("  " + "  ".join(f"{x:+.{decimals}f}" for x in row))


# ── SECTION 1: WHY attention? ─────────────────────────────────
# Problem with simple MLP on sequences:
#   "The bank by the river" vs "The bank had a vault"
#   "bank" means different things. An MLP treats "bank" identically
#   regardless of context. We need context-DEPENDENT representations.
#
# Attention solution:
#   Let each token LOOK AT all other tokens and collect information.
#   The amount of "looking" (weight) depends on content, not just position.
#   "bank" near "river" → high attention to "river", low to "vault".
#
# Formal setup:
#   Query Q: "what am I looking for?"
#   Key   K: "what do I contain?"
#   Value V: "what do I give if selected?"
#
#   Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V


# ── SECTION 2: Single-head attention, step by step ────────────

T = 4      # sequence length (4 tokens)
d_model = 6  # embedding dimension
d_k = 4    # key/query dimension (can differ from d_model)
d_v = 4    # value dimension

# Input: sequence of token embeddings, shape [T, d_model]
X = randn(T, d_model)
print_matrix(X, "X (input embeddings)")

# Projection matrices (LEARNED — backprop updates these)
W_Q = randn(d_model, d_k)  # [d_model, d_k]
W_K = randn(d_model, d_k)  # [d_model, d_k]
W_V = randn(d_model, d_v)  # [d_model, d_v]

# Step 1: Project input into Q, K, V spaces
Q = matmul(X, W_Q)   # [T, d_k]  "what each position is looking for"
K = matmul(X, W_K)   # [T, d_k]  "what each position contains"
V = matmul(X, W_V)   # [T, d_v]  "what each position provides"

print_matrix(Q, "Q (queries)")
print_matrix(K, "K (keys)")

# Step 2: Compute raw attention scores
# QKᵀ[i,j] = dot product of query_i with key_j
# = "how much does position i want to attend to position j?"
KT = transpose(K)        # [d_k, T]
scores = matmul(Q, KT)   # [T, T] — every pair (i, j)
print_matrix(scores, "QKᵀ (raw scores, before scaling)")

# WHY √d_k? As d_k grows, dot products grow in magnitude.
# Large logits → softmax becomes peaky (almost one-hot) → gradients vanish.
# Dividing by √d_k keeps variance ~1 regardless of dimension.
scale = math.sqrt(d_k)
scores_scaled = [[s / scale for s in row] for row in scores]
print_matrix(scores_scaled, "QKᵀ / √d_k (scaled scores)")

# Step 3: Apply causal mask (GPT: can't see future tokens)
# Upper triangle gets -inf → softmax → 0 weight
NEG_INF = -1e9
for i in range(T):
    for j in range(T):
        if j > i:  # future token
            scores_scaled[i][j] = NEG_INF
print_matrix(scores_scaled, "After causal mask (upper triangle → -∞)")

# Step 4: Softmax → attention weights
attn_weights = softmax_rows(scores_scaled)   # [T, T], rows sum to 1
print_matrix(attn_weights, "Attention weights (after softmax)")
# Each row is a probability distribution over positions 0..i
# Row 0: can only see itself (1.0 on position 0, 0 elsewhere)
# Row 3: distributes attention across positions 0,1,2,3

# Step 5: Weighted sum of values
output = matmul(attn_weights, V)   # [T, d_v]
print_matrix(output, "Attention output = attn_weights · V")

# Each output[i] is a weighted combination of all V vectors
# The weights (attn_weights[i]) are content-dependent.
# This is what lets "bank" near "river" produce a different representation
# than "bank" near "vault".


# ── SECTION 3: Multi-head attention ───────────────────────────
# Run attention H times in parallel, each with different W_Q, W_K, W_V.
# Concatenate outputs → linear projection.
#
# WHY? Each head can specialize:
#   Head 1: attends to syntactic dependencies ("subject ← verb")
#   Head 2: attends to coreference ("it" → "the cat")
#   Head 3: attends to nearby context
#
# d_k per head = d_model / H (so total params stay constant)

H = 2      # number of heads
d_k_h = d_model // H   # dimension per head

def single_head_attention(X, W_Q, W_K, W_V, causal=True):
    T = len(X)
    Q = matmul(X, W_Q)
    K = matmul(X, W_K)
    V = matmul(X, W_V)
    d_k_local = len(W_Q[0])
    KT = transpose(K)
    scores = matmul(Q, KT)
    scale = math.sqrt(d_k_local)
    scores = [[s/scale for s in row] for row in scores]
    if causal:
        for i in range(T):
            for j in range(T):
                if j > i:
                    scores[i][j] = -1e9
    weights = softmax_rows(scores)
    return matmul(weights, V)

# Each head has its own projection matrices
heads = []
for h in range(H):
    W_Q_h = randn(d_model, d_k_h)
    W_K_h = randn(d_model, d_k_h)
    W_V_h = randn(d_model, d_k_h)
    head_out = single_head_attention(X, W_Q_h, W_K_h, W_V_h)  # [T, d_k_h]
    heads.append(head_out)

# Concatenate heads: [T, H*d_k_h] = [T, d_model]
concat = [[heads[h][i][dh] for h in range(H) for dh in range(d_k_h)]
          for i in range(T)]
print_matrix(concat, f"Multi-head concat (H={H} heads concatenated)")

# Final linear projection W_O: [d_model, d_model]
W_O = randn(d_model, d_model)
mha_out = matmul(concat, W_O)
print_matrix(mha_out, "Multi-head attention output (after W_O projection)")


# ── SECTION 4: Positional Encoding ────────────────────────────
# Attention has no sense of ORDER. "cat sat mat" and "mat sat cat"
# produce the same attention scores (just rearranged).
# Solution: add position information to embeddings before attention.
#
# Sinusoidal PE (original Transformer):
#   PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#
# EE angle: this is EXACTLY a Fourier decomposition.
# Each dimension oscillates at a different frequency.
# Low dimensions: low frequency (slow-changing, encodes large-scale position)
# High dimensions: high frequency (fast-changing, encodes fine position)
# Any position has a UNIQUE signature across all frequencies.

def positional_encoding(T, d_model):
    PE = []
    for pos in range(T):
        row = []
        for i in range(d_model // 2):
            freq = pos / (10000 ** (2*i / d_model))
            row.append(math.sin(freq))  # even dim
            row.append(math.cos(freq))  # odd dim
        PE.append(row)
    return PE

PE = positional_encoding(T, d_model)
print_matrix(PE, "Positional Encoding (sinusoidal)")

# Token embeddings + positional encoding = input to transformer
X_with_pos = add_matrices(X, PE)
print_matrix(X_with_pos, "X + PE (input to transformer)")


# ── SECTION 5: Layer Norm (the why) ───────────────────────────
# After each sub-layer (attention, FFN), normalize the output.
# WHY: keeps activations in a reasonable range → stable training.
# Unlike batch norm: operates on feature dimension, not batch.
# Works for single samples, variable-length sequences.
#
# LayerNorm(x) = γ * (x - μ) / (σ + ε) + β
# γ, β are LEARNED (scale and shift after normalization)

def layer_norm(x, gamma=None, beta=None, eps=1e-5):
    d = len(x)
    if gamma is None: gamma = [1.0] * d
    if beta  is None: beta  = [0.0] * d
    mu    = sum(x) / d
    var   = sum((xi - mu)**2 for xi in x) / d
    x_hat = [(xi - mu) / math.sqrt(var + eps) for xi in x]
    return [gamma[i]*x_hat[i] + beta[i] for i in range(d)]

sample_vec = [3.0, 1.0, 0.2, -1.5, 2.3, -0.8]
normed = layer_norm(sample_vec)
print(f"\nBefore LayerNorm: mean={sum(sample_vec)/len(sample_vec):.3f}, std≈{math.sqrt(sum((x-sum(sample_vec)/len(sample_vec))**2 for x in sample_vec)/len(sample_vec)):.3f}")
print(f"After  LayerNorm: mean={sum(normed)/len(normed):.6f}, std≈{math.sqrt(sum((x-sum(normed)/len(normed))**2 for x in normed)/len(normed)):.3f}")
# After: mean≈0, std≈1


# ── WHAT TO DO NEXT ───────────────────────────────────────────
# 1. Watch videos/06_gpt_from_scratch.mp4 — Karpathy implements this in PyTorch
# 2. Read papers/01_attention_is_all_you_need.pdf — Section 3 (just 2 pages)
# 3. Open repos/nanoGPT/model.py — find CausalSelfAttention class
#    Map every line to what you just implemented here.
# 4. Move to 04_transformer_block.py
