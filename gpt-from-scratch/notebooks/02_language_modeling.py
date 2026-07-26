# ============================================================
# NOTEBOOK 2: Language Modeling — The Problem GPT Solves
# Goal: Understand P(next_token | context) from first principles.
# Prereq: Notebook 1 (you understand gradients now).
# ============================================================

import math
import random
from collections import defaultdict

# ── SECTION 1: What IS language modeling? ────────────────────
# Given: "The cat sat on the"
# Predict: probability distribution over next word
#
# GPT models: P(w_n | w_1, w_2, ..., w_{n-1})
# Training: maximize P of the ACTUAL next token.
# Loss: Cross-entropy = -log P(correct_token)
#
# If model says P("mat")=0.8, P("floor")=0.1, P("dog")=0.1
# and true next token is "mat" → loss = -log(0.8) = 0.22
# If model says P("mat")=0.01 → loss = -log(0.01) = 4.6
# Lower loss = better model.


# ── SECTION 2: Bigram model (stupidest language model) ────────
# P(next_char | current_char) — only looks 1 char back.
# This is makemore level 1.

text = "hello world. the cat sat on the mat. the dog ran."
chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}  # char → int
itos = {i: c for c, i in stoi.items()}      # int → char
V = len(chars)  # vocabulary size

print(f"Vocabulary ({V} chars): {chars}\n")

# Count bigrams
bigram_counts = defaultdict(lambda: defaultdict(int))
for a, b in zip(text, text[1:]):
    bigram_counts[a][b] += 1

# Convert to probabilities
bigram_probs = {}
for c1 in bigram_counts:
    total = sum(bigram_counts[c1].values())
    bigram_probs[c1] = {c2: cnt/total for c2, cnt in bigram_counts[c1].items()}

# Sample from bigram model
def sample_bigram(start_char, n=30):
    result = [start_char]
    current = start_char
    for _ in range(n):
        if current not in bigram_probs:
            break
        probs = bigram_probs[current]
        chars_list = list(probs.keys())
        p_list = list(probs.values())
        # weighted random sample
        r = random.random()
        cumsum = 0
        next_char = chars_list[-1]
        for ch, p in zip(chars_list, p_list):
            cumsum += p
            if r <= cumsum:
                next_char = ch
                break
        result.append(next_char)
        current = next_char
    return ''.join(result)

random.seed(42)
print("Bigram generated text:", sample_bigram('t'))
# Looks like garbage. Bigram has no context.


# ── SECTION 3: Cross-Entropy Loss (the math) ─────────────────
# This is the loss function for ALL language models including GPT.
#
# Setup:
#   - Vocabulary V words
#   - Model outputs a vector of V logits (raw unnormalized scores)
#   - Softmax converts logits → probabilities (sum to 1)
#   - Loss = -log(probability of the correct token)
#
# Why -log? Information theory: log(p) measures "surprise".
# -log(1.0) = 0    → model was certain and correct, no surprise
# -log(0.5) = 0.69 → model was uncertain
# -log(0.01) = 4.6 → model was almost certain about the WRONG thing

def softmax(logits):
    # Numerically stable: subtract max before exp
    m = max(logits)
    exp_shifted = [math.exp(x - m) for x in logits]
    s = sum(exp_shifted)
    return [e / s for e in exp_shifted]

def cross_entropy(logits, target_idx):
    probs = softmax(logits)
    return -math.log(probs[target_idx])

# Example: 4-token vocab, model outputs these logits
logits_good = [1.0, 5.0, 0.5, 0.2]   # model strongly predicts token 1
logits_bad  = [1.0, 1.1, 0.9, 0.95]  # model is nearly uniform (confused)
target = 1                             # correct answer is token 1

loss_good = cross_entropy(logits_good, target)
loss_bad  = cross_entropy(logits_bad,  target)

print(f"\nGood model loss: {loss_good:.4f}")   # small
print(f"Bad  model loss: {loss_bad:.4f}")    # large ≈ log(V) when uniform

# Baseline loss: -log(1/V) = log(V)
# If your model does no better than random, loss = log(V)
print(f"Random baseline (log V={V}): {math.log(V):.4f}")


# ── SECTION 4: Tokenization ───────────────────────────────────
# GPT doesn't operate on characters or words — it uses subwords (BPE).
# Intuition: "unbelievable" → ["un", "believ", "able"] or even smaller.
#
# WHY subwords:
#   - Characters: long sequences, slow
#   - Words: huge vocab (50k+), can't handle new words
#   - Subwords (BPE): ~50k tokens, handles any word
#
# Here's a toy BPE step manually:

def get_bigrams(word_freqs):
    pairs = defaultdict(int)
    for word, freq in word_freqs.items():
        symbols = word.split()
        for i in range(len(symbols)-1):
            pairs[(symbols[i], symbols[i+1])] += freq
    return pairs

def merge_vocab(pair, vocab):
    new_vocab = {}
    bigram = ' '.join(pair)
    replacement = ''.join(pair)
    for word in vocab:
        new_word = word.replace(bigram, replacement)
        new_vocab[new_word] = vocab[word]
    return new_vocab

# Toy corpus: space-separated characters
vocab = {
    'l o w </w>': 5,
    'l o w e r </w>': 2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3,
}

print("\n--- BPE merges ---")
for step in range(5):
    pairs = get_bigrams(vocab)
    best_pair = max(pairs, key=pairs.get)
    vocab = merge_vocab(best_pair, vocab)
    print(f"Step {step+1}: merged {best_pair} → count={pairs[best_pair]}")
    print(f"  Vocab: {list(vocab.keys())}\n")


# ── SECTION 5: Embeddings ─────────────────────────────────────
# Each token index maps to a vector in R^d (d=64 in tiny models, 12288 in GPT-4)
# This vector is LEARNED — it starts random and gets shaped by training.
#
# Why vectors and not just one-hot integers?
# Integers have no geometry. Distance/direction means nothing.
# Vectors: king - man + woman ≈ queen (famous example).
# The embedding space develops semantic structure automatically.

import random
random.seed(0)

d_model = 8   # embedding dim (GPT-3 uses 12288)
vocab_size = V

# Embedding table: shape [vocab_size, d_model]
# Each row is a token's learned representation
embedding_table = [[random.gauss(0, 0.02) for _ in range(d_model)]
                   for _ in range(vocab_size)]

# Lookup: token 'h' (index stoi['h']) → embedding vector
token = 'h'
idx = stoi[token]
emb = embedding_table[idx]
print(f"Embedding of '{token}' (idx={idx}): {[f'{x:.3f}' for x in emb]}")

# In GPT: EVERY token in the input sequence gets looked up like this.
# Result: a matrix of shape [seq_len, d_model]
# That matrix is what flows into the transformer layers.


# ── WHAT TO DO NEXT ───────────────────────────────────────────
# 1. Watch videos/02_makemore_bigram.mp4 — Karpathy walks through this in PyTorch
# 2. Open repos/makemore/makemore.py — look at the bigram model section
# 3. Move to 03_attention.py — this is where things get interesting
