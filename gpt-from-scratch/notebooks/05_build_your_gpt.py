# ============================================================
# NOTEBOOK 5: Build GPT in PyTorch — Your Implementation
# Goal: Write the full model yourself. Every line deliberate.
# Prereq: Notebooks 1–4. Watch video 06 first.
# ============================================================
#
# Run: source ../.venv/bin/activate && python 05_build_your_gpt.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# ── Hyperparams (tiny model, trains on CPU) ───────────────────
# Start with these. After it works, scale up.
BLOCK_SIZE  = 64     # context length (max tokens GPT sees at once)
BATCH_SIZE  = 16     # sequences per batch
D_MODEL     = 128    # embedding dimension
N_HEAD      = 4      # attention heads (D_MODEL must be divisible by N_HEAD)
N_LAYER     = 4      # transformer blocks
D_FF        = D_MODEL * 4  # feedforward hidden dim
DROPOUT     = 0.1
VOCAB_SIZE  = 65     # Shakespeare char-level: 65 unique chars
MAX_ITERS   = 2000
LR          = 3e-4
DEVICE      = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")


# ── Data loading (Shakespeare, comes with nanoGPT) ────────────
import os

# Try to use the shakespeare data from nanoGPT if available
data_path = os.path.join(os.path.dirname(__file__),
                         '../repos/nanoGPT/data/shakespeare_char/train.bin')
if os.path.exists(data_path):
    import numpy as np
    train_data = np.memmap(data_path, dtype=np.uint16, mode='r')
    val_path = data_path.replace('train.bin', 'val.bin')
    val_data = np.memmap(val_path, dtype=np.uint16, mode='r') if os.path.exists(val_path) else train_data[:1000]
    print(f"Loaded Shakespeare data: {len(train_data):,} train tokens")
    USE_SHAKESPEARE = True
else:
    # Fallback: tiny synthetic data so the code still runs
    print("Shakespeare data not found. Using synthetic data.")
    print("To use real data: cd repos/nanoGPT/data/shakespeare_char && python prepare.py")
    train_data = torch.randint(0, VOCAB_SIZE, (10000,))
    val_data   = torch.randint(0, VOCAB_SIZE, (1000,))
    USE_SHAKESPEARE = False

def get_batch(split):
    data = train_data if split == 'train' else val_data
    if USE_SHAKESPEARE:
        import numpy as np
        data = np.array(data)
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    if USE_SHAKESPEARE:
        x = torch.stack([torch.from_numpy(data[i  :i+BLOCK_SIZE].astype(int)) for i in ix])
        y = torch.stack([torch.from_numpy(data[i+1:i+BLOCK_SIZE+1].astype(int)) for i in ix])
    else:
        x = torch.stack([data[i  :i+BLOCK_SIZE] for i in ix])
        y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x.to(DEVICE), y.to(DEVICE)


# ── Model implementation ──────────────────────────────────────

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_head, dropout):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_k = d_model // n_head

        # Q, K, V projections — all in one matrix for efficiency
        self.c_attn = nn.Linear(d_model, 3 * d_model)   # Projects to Q, K, V at once
        self.c_proj = nn.Linear(d_model, d_model)        # W_O output projection
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        # Causal mask: lower triangle = 1, upper triangle = 0
        # register_buffer: not a parameter, but saved with model state
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)).view(1, 1, BLOCK_SIZE, BLOCK_SIZE)
        )

    def forward(self, x):
        B, T, C = x.shape   # batch, time, channels (d_model)

        # Compute Q, K, V all at once, then split
        q, k, v = self.c_attn(x).split(C, dim=2)   # each: [B, T, d_model]

        # Reshape for multi-head: [B, n_head, T, d_k]
        def reshape(t):
            return t.view(B, T, self.n_head, self.d_k).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)

        # Scaled dot-product attention
        # QKᵀ: [B, n_head, T, d_k] @ [B, n_head, d_k, T] = [B, n_head, T, T]
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.d_k))

        # Causal mask: mask out future positions with -inf
        att = att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))

        # Softmax: each row becomes a probability distribution
        att = F.softmax(att, dim=-1)
        att = self.attn_drop(att)

        # Weighted sum of values: [B, n_head, T, d_k]
        y = att @ v

        # Reassemble heads: [B, T, d_model]
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return self.proj_drop(self.c_proj(y))


class FFN(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),             # Gaussian Error Linear Unit
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)   # applied to each position independently


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_head, d_ff, dropout):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, dropout)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FFN(d_model, d_ff, dropout)

    def forward(self, x):
        # Pre-Norm + residual (modern GPTs use this order)
        x = x + self.attn(self.ln1(x))   # communicate: gather from other positions
        x = x + self.ffn(self.ln2(x))    # compute: process gathered info
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_layer, n_head, d_ff,
                 block_size, dropout):
        super().__init__()
        self.block_size = block_size

        self.transformer = nn.ModuleDict({
            'token_emb': nn.Embedding(vocab_size, d_model),
            'pos_emb':   nn.Embedding(block_size, d_model),  # learned positions
            'drop':      nn.Dropout(dropout),
            'blocks':    nn.ModuleList([
                TransformerBlock(d_model, n_head, d_ff, dropout)
                for _ in range(n_layer)
            ]),
            'ln_f':      nn.LayerNorm(d_model),   # final layer norm
        })

        # Language model head: project d_model → vocab_size
        # Weight tying: same weights as token_emb (halves params, improves quality)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.transformer.token_emb.weight

        # Initialize weights (important for stable training)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= self.block_size

        # 1. Embed tokens + positions
        tok = self.transformer.token_emb(idx)          # [B, T, d_model]
        pos = self.transformer.pos_emb(
            torch.arange(T, device=idx.device))        # [T, d_model]
        x = self.transformer.drop(tok + pos)           # [B, T, d_model]

        # 2. Run through all transformer blocks
        for block in self.transformer.blocks:
            x = block(x)

        # 3. Final layer norm
        x = self.transformer.ln_f(x)                  # [B, T, d_model]

        # 4. Project to vocabulary
        logits = self.lm_head(x)                       # [B, T, vocab_size]

        # 5. Compute loss if targets are provided
        loss = None
        if targets is not None:
            # Reshape for cross_entropy: [B*T, vocab_size] vs [B*T]
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            # Crop context to block_size
            idx_cond = idx[:, -self.block_size:]

            # Forward
            logits, _ = self(idx_cond)

            # Take logits at the last position
            logits = logits[:, -1, :] / temperature   # [B, vocab_size]

            # Optional: top-k sampling (only sample from k most likely tokens)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            # Sample
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)   # [B, 1]
            idx = torch.cat([idx, next_tok], dim=1)

        return idx


# ── Instantiate and train ─────────────────────────────────────

model = GPT(
    vocab_size=VOCAB_SIZE,
    d_model=D_MODEL,
    n_layer=N_LAYER,
    n_head=N_HEAD,
    d_ff=D_FF,
    block_size=BLOCK_SIZE,
    dropout=DROPOUT,
).to(DEVICE)

n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel parameters: {n_params:,} ({n_params/1e6:.2f}M)")

optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

# Training loop
print(f"\nTraining for {MAX_ITERS} iterations...")
for i in range(MAX_ITERS):
    xb, yb = get_batch('train')

    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % 200 == 0:
        model.eval()
        with torch.no_grad():
            xv, yv = get_batch('val')
            _, val_loss = model(xv, yv)
        model.train()
        print(f"  step {i:4d} | train loss {loss.item():.4f} | val loss {val_loss.item():.4f}")

# ── Generate text ─────────────────────────────────────────────
print("\n--- Generated text (after training) ---")
model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
generated = model.generate(context, max_new_tokens=200, temperature=0.8, top_k=40)

if USE_SHAKESPEARE:
    # Decode back to characters
    data_dir = os.path.join(os.path.dirname(__file__), '../repos/nanoGPT/data/shakespeare_char/')
    meta_path = os.path.join(data_dir, 'meta.pkl')
    if os.path.exists(meta_path):
        import pickle
        with open(meta_path, 'rb') as f:
            meta = pickle.load(f)
        itos = meta['itos']
        decoded = ''.join([itos[i] for i in generated[0].tolist()])
        print(decoded)
    else:
        print(generated[0].tolist())
else:
    print(generated[0].tolist())


# ── EXERCISES (do these after it runs) ───────────────────────
# 1. Change N_LAYER=1 and D_MODEL=32. Does it generate worse text?
# 2. Remove the causal mask. What happens? WHY does it matter?
# 3. Change temperature=0.1 (very confident) vs 2.0 (very random). Compare.
# 4. Remove residual connections (x = block.attn(x) not x + ...). Does training diverge?
# 5. Remove LayerNorm. Does training diverge? Check loss curve.
# 6. Count params manually: does your count match n_params above?
