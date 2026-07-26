# ============================================================
# NOTEBOOK 00b: PyTorch — Everything You Need for This Project
# Goal: Understand tensors, autograd, and nn.Module from scratch.
# No assumptions. Pure explanation + runnable examples.
# ============================================================
#
# Run: source ../.venv/bin/activate && python 00b_pytorch_crash_course.py

import torch
import torch.nn as nn
import torch.nn.functional as F

print(f"PyTorch version: {torch.__version__}\n")


# ════════════════════════════════════════════════════════════
# PART 1: TENSORS
# ════════════════════════════════════════════════════════════
#
# A tensor is just a multi-dimensional array (like numpy).
# Dimension 0 = scalar, 1 = vector, 2 = matrix, 3+ = tensor.
#
# PyTorch tensors live on CPU or GPU and support autograd.

print("=" * 50)
print("PART 1: TENSORS")
print("=" * 50)

# ── Creating tensors ──────────────────────────────────────────
a = torch.tensor(3.14)                    # scalar, shape=[]
b = torch.tensor([1.0, 2.0, 3.0])        # vector, shape=[3]
c = torch.tensor([[1,2,3],[4,5,6]])       # matrix, shape=[2,3]
d = torch.zeros(3, 4)                     # 3x4 zeros
e = torch.ones(2, 3)                      # 2x3 ones
f = torch.randn(3, 3)                     # random normal (mean=0, std=1)
g = torch.arange(0, 10, 2)               # [0, 2, 4, 6, 8]

print(f"scalar:    {a}  shape={a.shape}  dtype={a.dtype}")
print(f"vector:    {b}  shape={b.shape}")
print(f"matrix:\n{c}  shape={c.shape}")
print(f"zeros:\n{d}")
print(f"arange:    {g}")

# ── Shape: the most important property ───────────────────────
# shape tells you the size along each dimension.
# In GPT: tensors are [Batch, Time, Channels] = [B, T, C]

x = torch.randn(4, 8, 16)    # batch of 4, sequence of 8 tokens, 16-dim embeddings
print(f"\nx.shape = {x.shape}")   # torch.Size([4, 8, 16])
print(f"x.ndim  = {x.ndim}")     # 3 dimensions
print(f"x.numel() = {x.numel()}") # 4*8*16 = 512 total elements

# ── Indexing ──────────────────────────────────────────────────
v = torch.tensor([10, 20, 30, 40, 50])
print(f"\nv[0]    = {v[0]}")          # first element: 10
print(f"v[-1]   = {v[-1]}")           # last element: 50
print(f"v[1:3]  = {v[1:3]}")          # slice: [20, 30]
print(f"v[::2]  = {v[::2]}")          # every other: [10, 30, 50]

m = torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
print(f"\nm[0]    = {m[0]}")           # first row: [1,2,3]
print(f"m[:,1]  = {m[:,1]}")          # second column: [2,5,8]
print(f"m[1,2]  = {m[1,2]}")          # element at row=1, col=2: 6

# ── Reshaping ─────────────────────────────────────────────────
# reshape/view: change shape without changing data
# contiguous(): ensures memory layout is correct before view()

t = torch.arange(12)          # [0..11], shape=[12]
print(f"\nt:           {t}")
print(f"t.view(3,4):\n{t.view(3,4)}")
print(f"t.view(2,2,3):\n{t.view(2,2,3)}")

# flatten: any shape → 1D
x = torch.randn(2, 3, 4)
print(f"\nx.shape={x.shape} → x.flatten().shape={x.flatten().shape}")

# ── Squeeze / unsqueeze: add or remove dimensions of size 1 ──
# Used constantly in GPT for broadcasting.
x = torch.tensor([1.0, 2.0, 3.0])   # shape [3]
print(f"\nx.shape:              {x.shape}")
print(f"x.unsqueeze(0).shape: {x.unsqueeze(0).shape}")  # [1, 3] — add batch dim
print(f"x.unsqueeze(1).shape: {x.unsqueeze(1).shape}")  # [3, 1] — add feature dim

y = torch.randn(1, 5, 1)
print(f"\ny.shape:           {y.shape}")
print(f"y.squeeze().shape: {y.squeeze().shape}")     # [5] — remove all size-1 dims

# ── Math operations ───────────────────────────────────────────
a = torch.tensor([1.0, 2.0, 3.0])
b = torch.tensor([4.0, 5.0, 6.0])

print(f"\na + b    = {a + b}")             # element-wise add
print(f"a * b    = {a * b}")             # element-wise multiply
print(f"a ** 2   = {a ** 2}")            # element-wise power
print(f"a.sum()  = {a.sum()}")           # sum all elements
print(f"a.mean() = {a.mean()}")          # mean
print(f"a.max()  = {a.max()}")           # max value

# Matrix multiplication: THE most important operation in GPT
A = torch.randn(3, 4)   # 3×4 matrix
B = torch.randn(4, 5)   # 4×5 matrix
C = A @ B               # 3×5 matrix   (A @ B = matmul)
print(f"\nA@B: ({A.shape}) @ ({B.shape}) = {C.shape}")

# Batched matmul: automatically handles batch dimension
A = torch.randn(8, 3, 4)   # batch of 8 matrices, each 3×4
B = torch.randn(8, 4, 5)   # batch of 8 matrices, each 4×5
C = A @ B                   # [8, 3, 5]
print(f"Batched A@B: {A.shape} @ {B.shape} = {C.shape}")

# transpose: swap two dimensions
x = torch.randn(3, 4)
print(f"\nx.shape={x.shape} → x.T.shape={x.T.shape}")           # 2D shorthand
print(f"x.transpose(0,1).shape={x.transpose(0,1).shape}")       # explicit dims

# ── Broadcasting ──────────────────────────────────────────────
# Smaller tensor is "broadcast" to match larger tensor.
# Rule: align from right, extend dims of size 1.

a = torch.ones(3, 1)      # shape [3, 1]
b = torch.ones(1, 4)      # shape [1, 4]
print(f"\na.shape={a.shape}, b.shape={b.shape}")
print(f"(a+b).shape={( a+b).shape}")   # broadcasts to [3, 4]

# Common use in GPT: add positional encoding [T, C] to token embeddings [B, T, C]
tok = torch.randn(4, 8, 16)   # [B, T, C]
pos = torch.randn(8, 16)      # [T, C] — no batch dim
result = tok + pos             # broadcasts pos across batch dim
print(f"tok+pos: {tok.shape} + {pos.shape} = {result.shape}")


# ════════════════════════════════════════════════════════════
# PART 2: AUTOGRAD
# ════════════════════════════════════════════════════════════
#
# PyTorch tracks every operation on tensors with requires_grad=True.
# .backward() computes all gradients automatically.
# This is the same idea as the Value class in notebook 01, at scale.

print("\n" + "=" * 50)
print("PART 2: AUTOGRAD")
print("=" * 50)

# ── Simple example: f(x) = x^2 ───────────────────────────────
x = torch.tensor(3.0, requires_grad=True)   # ← tell PyTorch to track this
f = x ** 2                                   # forward pass: f = 9
f.backward()                                 # backward pass: compute df/dx
print(f"\nf = x^2 at x=3")
print(f"f.data = {f.item():.1f}")
print(f"x.grad = {x.grad.item():.1f}")       # df/dx = 2x = 6.0

# ── Gradient accumulates — zero it before each step ──────────
# THIS IS A COMMON BUG. PyTorch accumulates gradients by default.
x = torch.tensor(2.0, requires_grad=True)

for step in range(3):
    loss = x ** 2
    loss.backward()
    print(f"step {step}: x.grad = {x.grad.item():.1f}")  # 4, 8, 12 — accumulating!
    # FIX: x.grad.zero_() or optimizer.zero_grad() before each backward

# ── The full training loop pattern ───────────────────────────
print("\nCorrect training loop pattern:")
x = torch.tensor(2.0, requires_grad=True)

for step in range(5):
    # 1. Forward
    loss = x ** 2

    # 2. Zero grads BEFORE backward (critical)
    if x.grad is not None:
        x.grad.zero_()

    # 3. Backward
    loss.backward()

    # 4. Update (gradient descent step: move x in direction of -grad)
    with torch.no_grad():      # ← don't track this update operation
        x -= 0.1 * x.grad

    print(f"  step {step}: x={x.item():.4f}, loss={loss.item():.4f}")
# x should converge toward 0 (minimum of x^2)

# ── no_grad: disable tracking for inference ──────────────────
# During inference (generating text), you don't need gradients.
# torch.no_grad() skips the computation graph → faster + less memory.
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
with torch.no_grad():
    y = x * 2   # no graph built
print(f"\nWith no_grad: y.requires_grad = {y.requires_grad}")  # False


# ════════════════════════════════════════════════════════════
# PART 3: nn.Module — Building Blocks
# ════════════════════════════════════════════════════════════
#
# nn.Module is the base class for ALL PyTorch models.
# It automatically tracks parameters, handles .to(device), .train()/.eval(), etc.

print("\n" + "=" * 50)
print("PART 3: nn.Module")
print("=" * 50)

# ── nn.Linear ────────────────────────────────────────────────
# The most basic layer: y = x @ W.T + b
# Parameters W and b are automatically tracked.

linear = nn.Linear(in_features=4, out_features=2)
x = torch.randn(3, 4)        # batch of 3 vectors, each dim=4
y = linear(x)                 # shape [3, 2]
print(f"\nnn.Linear(4→2): input {x.shape} → output {y.shape}")
print(f"Weight shape: {linear.weight.shape}")  # [2, 4]
print(f"Bias shape:   {linear.bias.shape}")    # [2]

# ── nn.Embedding ─────────────────────────────────────────────
# Lookup table: integer index → dense vector.
# Used for token embeddings and positional embeddings in GPT.

vocab_size = 10
d_model = 4
emb = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

token_ids = torch.tensor([0, 3, 7, 3])    # a sequence of 4 token ids
vectors = emb(token_ids)                   # shape [4, 4]
print(f"\nnn.Embedding({vocab_size}, {d_model}):")
print(f"input ids: {token_ids.tolist()}")
print(f"output:    shape={vectors.shape}")
print(f"token 3 appears twice → same vector both times:")
print(f"  {vectors[1].tolist()}")
print(f"  {vectors[3].tolist()}")  # identical

# ── nn.LayerNorm ─────────────────────────────────────────────
# Normalize each vector to mean=0, std=1, then scale+shift.
ln = nn.LayerNorm(normalized_shape=8)
x = torch.randn(4, 8)    # batch of 4 vectors, dim=8
y = ln(x)
print(f"\nLayerNorm: each row → mean≈0, std≈1")
print(f"Before: mean={x[0].mean().item():.3f}, std={x[0].std().item():.3f}")
print(f"After:  mean={y[0].mean().item():.3f}, std={y[0].std().item():.3f}")

# ── nn.Dropout ───────────────────────────────────────────────
# Randomly zeroes some elements during training → regularization.
# Disabled automatically during .eval() mode.
drop = nn.Dropout(p=0.5)
x = torch.ones(2, 8)
drop.train()
print(f"\nDropout (train): {drop(x)[0].tolist()}")   # some zeros
drop.eval()
print(f"Dropout (eval):  {drop(x)[0].tolist()}")    # all ones (disabled)

# ── Building your own module ──────────────────────────────────
# Subclass nn.Module. Define layers in __init__, forward pass in forward().

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()          # ALWAYS call super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))    # first layer + activation
        x = self.fc2(x)            # output layer (no activation — raw logits)
        return x

mlp = MLP(4, 8, 2)
x = torch.randn(3, 4)
out = mlp(x)
print(f"\nMLP(4→8→2): {x.shape} → {out.shape}")

# Count parameters
n_params = sum(p.numel() for p in mlp.parameters())
print(f"Parameters: {n_params}")   # 4*8+8 + 8*2+2 = 58

# ── nn.Sequential ─────────────────────────────────────────────
# Quick way to stack layers when there's no branching.
net = nn.Sequential(
    nn.Linear(4, 8),
    nn.ReLU(),
    nn.Linear(8, 2),
)
print(f"\nSequential: {net(torch.randn(3,4)).shape}")


# ════════════════════════════════════════════════════════════
# PART 4: F (torch.nn.functional) — Functions vs Layers
# ════════════════════════════════════════════════════════════
#
# nn.Linear etc. = stateful (has weights)
# F.relu, F.softmax etc. = stateless functions (no weights)
# Use F.* when you just need the math, not a learnable layer.

print("\n" + "=" * 50)
print("PART 4: F.* functions")
print("=" * 50)

logits = torch.tensor([1.0, 2.0, 3.0, 4.0])

# Softmax: logits → probabilities (sum to 1)
probs = F.softmax(logits, dim=0)
print(f"\nF.softmax: {logits.tolist()} → {[f'{p:.3f}' for p in probs.tolist()]}")
print(f"sum = {probs.sum().item():.4f}")  # always 1.0

# Log softmax: more numerically stable than log(softmax(x))
log_probs = F.log_softmax(logits, dim=0)
print(f"F.log_softmax: {[f'{p:.3f}' for p in log_probs.tolist()]}")

# Cross entropy: combines log_softmax + NLL loss
# Input: raw logits (NOT probabilities), shape [B, C]
# Target: class indices, shape [B]
logits_batch = torch.randn(4, 5)       # 4 samples, 5 classes
targets = torch.tensor([2, 0, 4, 1])   # correct class for each sample
loss = F.cross_entropy(logits_batch, targets)
print(f"\nF.cross_entropy: loss = {loss.item():.4f}")
print(f"(random baseline ≈ log(5) = {torch.log(torch.tensor(5.0)).item():.4f})")

# ReLU, GELU
x = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
print(f"\nReLU:  {F.relu(x).tolist()}")
print(f"GELU:  {[f'{v:.3f}' for v in F.gelu(x).tolist()]}")


# ════════════════════════════════════════════════════════════
# PART 5: The Training Loop
# ════════════════════════════════════════════════════════════
#
# Every PyTorch training loop has the same 5 steps.
# Memorize this pattern — it's ALL of training.

print("\n" + "=" * 50)
print("PART 5: Training Loop")
print("=" * 50)

# Task: classify 2D points as class 0 or 1
torch.manual_seed(42)
X = torch.randn(100, 2)
y = (X[:, 0] + X[:, 1] > 0).long()   # label: 1 if sum of coords > 0

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 2))
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

for step in range(200):
    # ① Forward pass
    logits = model(X)

    # ② Compute loss
    loss = F.cross_entropy(logits, y)

    # ③ Zero gradients (clear previous step's grads)
    optimizer.zero_grad()

    # ④ Backward pass (compute gradients)
    loss.backward()

    # ⑤ Update weights
    optimizer.step()

    if step % 50 == 0:
        acc = (logits.argmax(dim=1) == y).float().mean()
        print(f"  step {step:3d}: loss={loss.item():.4f}, acc={acc.item():.2%}")

# ── train() vs eval() ─────────────────────────────────────────
# model.train() → enables Dropout, BatchNorm tracks stats
# model.eval()  → disables Dropout, BatchNorm uses running stats
# ALWAYS switch to eval() before generating/inferring.

model.eval()
with torch.no_grad():
    test_input = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    preds = model(test_input).argmax(dim=1)
    print(f"\nTest predictions: {preds.tolist()}")  # should be [1, 0]


# ════════════════════════════════════════════════════════════
# PART 6: Tensor Operations Used in GPT Specifically
# ════════════════════════════════════════════════════════════

print("\n" + "=" * 50)
print("PART 6: GPT-specific operations")
print("=" * 50)

# ── view + transpose for multi-head attention ─────────────────
# This reshaping is in CausalSelfAttention.forward()
B, T, C, H = 2, 8, 16, 4   # batch, time, channels, heads
d_k = C // H                 # dim per head = 4

x = torch.randn(B, T, C)
# Reshape to separate heads: [B, T, C] → [B, T, H, d_k] → [B, H, T, d_k]
x_heads = x.view(B, T, H, d_k).transpose(1, 2)
print(f"Multi-head reshape: {x.shape} → {x_heads.shape}")

# Undo at the end of attention
x_back = x_heads.transpose(1, 2).contiguous().view(B, T, C)
print(f"Undo reshape: {x_heads.shape} → {x_back.shape}")
# Note: .contiguous() is needed before .view() after transpose.
# Reason: transpose doesn't move memory, just changes strides.
# .view() requires contiguous memory layout.

# ── masked_fill: applying causal mask ─────────────────────────
T = 5
scores = torch.randn(1, 1, T, T)
mask = torch.tril(torch.ones(T, T))   # lower triangle = 1
print(f"\nCausal mask:\n{mask}")

masked = scores.masked_fill(mask == 0, float('-inf'))
after_softmax = F.softmax(masked, dim=-1)
print(f"After softmax (each row sums to 1, no future leakage):\n{after_softmax[0,0].round(decimals=3)}")

# ── split: dividing Q, K, V from one projection ───────────────
d_model = 12
proj = nn.Linear(d_model, 3 * d_model)   # all three at once
x = torch.randn(2, 5, d_model)
qkv = proj(x)                             # [2, 5, 36]
q, k, v = qkv.split(d_model, dim=2)      # each [2, 5, 12]
print(f"\nQ/K/V split: {qkv.shape} → {q.shape}, {k.shape}, {v.shape}")

# ── torch.arange for positional indices ───────────────────────
T = 8
pos_idx = torch.arange(T)                 # [0, 1, 2, ..., 7]
print(f"\nPosition indices: {pos_idx.tolist()}")
# In GPT: pos_emb(torch.arange(T)) → [T, d_model]

# ── topk for sampling ─────────────────────────────────────────
logits = torch.tensor([0.1, 5.2, 0.3, 4.1, 0.5])
top_k = 2
values, indices = torch.topk(logits, top_k)
print(f"\ntopk({top_k}): values={values.tolist()}, indices={indices.tolist()}")
# Used in generate() to only sample from top-k most likely tokens.

# ── torch.multinomial for sampling ───────────────────────────
probs = torch.tensor([0.1, 0.6, 0.2, 0.1])
sample = torch.multinomial(probs, num_samples=5, replacement=True)
print(f"multinomial samples (expect mostly index 1): {sample.tolist()}")


# ════════════════════════════════════════════════════════════
# CHEATSHEET SUMMARY
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 50)
print("QUICK REFERENCE")
print("=" * 50)
print("""
TENSOR CREATION
  torch.tensor([1,2,3])      from list
  torch.zeros(3, 4)          3×4 zeros
  torch.ones(3, 4)           3×4 ones
  torch.randn(3, 4)          3×4 random normal
  torch.arange(0, 10)        [0..9]

SHAPE OPS
  x.shape                    dimensions
  x.view(2, -1)              reshape (-1 = infer)
  x.transpose(1, 2)          swap dims 1 and 2
  x.unsqueeze(0)             add dim at position 0
  x.squeeze()                remove all size-1 dims
  x.contiguous()             make memory contiguous

MATH
  x @ y                      matrix multiply
  x * y                      element-wise multiply
  x.sum(dim=1)               sum along dim 1
  x.mean()                   mean of all elements
  x.argmax(dim=-1)           index of max along last dim
  torch.topk(x, k)           top-k values and indices

AUTOGRAD
  x = torch.tensor(v, requires_grad=True)
  loss.backward()            compute all gradients
  x.grad                     gradient of loss w.r.t. x
  optimizer.zero_grad()      clear gradients before backward
  with torch.no_grad(): ...  disable tracking (inference)

COMMON LAYERS
  nn.Linear(in, out)         y = xW^T + b
  nn.Embedding(V, d)         integer → vector lookup
  nn.LayerNorm(d)            normalize + scale + shift
  nn.Dropout(p)              randomly zero elements

FUNCTIONS (no weights)
  F.softmax(x, dim=-1)       logits → probabilities
  F.cross_entropy(logits, y) NLL loss (takes raw logits)
  F.relu(x)                  max(0, x)
  F.gelu(x)                  smooth relu

TRAINING LOOP (memorize this)
  logits = model(x)          ① forward
  loss = F.cross_entropy(...)② compute loss
  optimizer.zero_grad()      ③ zero grads
  loss.backward()            ④ backward
  optimizer.step()           ⑤ update weights

MODEL MODES
  model.train()              enable dropout etc.
  model.eval()               disable dropout (inference)
  model.parameters()         all learnable params
  sum(p.numel() for p in model.parameters())  count params
""")
