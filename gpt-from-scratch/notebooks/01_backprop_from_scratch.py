# ============================================================
# NOTEBOOK 1: Backpropagation from Scratch
# Goal: Understand WHY gradients flow backward, not just HOW.
# Do this BEFORE watching micrograd video.
# ============================================================
#
# Run: python 01_backprop_from_scratch.py
# Or paste sections into a REPL one at a time.

# ── SECTION 1: The Simplest Possible Example ──────────────────
# f(x) = x^2
# df/dx = 2x
# At x=3: f=9, df/dx=6

# In PyTorch (once you have internet, use this to verify):
# import torch
# x = torch.tensor(3.0, requires_grad=True)
# f = x**2
# f.backward()
# print(x.grad)  # → 6.0

# We'll do it by hand first.

def f(x): return x**2
def df_dx(x): return 2*x  # analytical gradient

x = 3.0
h = 1e-5  # tiny nudge
numerical_grad = (f(x+h) - f(x)) / h  # rise over run
analytical_grad = df_dx(x)

print(f"Numerical gradient:  {numerical_grad:.6f}")   # ≈ 6.000010
print(f"Analytical gradient: {analytical_grad:.6f}")  # = 6.000000
# These should match. This is ALL a gradient is: slope of the function at a point.


# ── SECTION 2: Chain Rule ─────────────────────────────────────
# g(x) = exp(x^2)
# dg/dx = dg/d(x^2) * d(x^2)/dx = exp(x^2) * 2x
#
# Chain rule: if you have f(g(x)), then df/dx = df/dg * dg/dx
# GPT is just a very deep chain of such functions.

import math

def g(x): return math.exp(x**2)

x = 1.0
h = 1e-7
numerical  = (g(x+h) - g(x)) / h
analytical = math.exp(x**2) * 2*x  # chain rule by hand

print(f"\nChain rule — Numerical:  {numerical:.6f}")
print(f"Chain rule — Analytical: {analytical:.6f}")


# ── SECTION 3: Build Value class (tiny autograd) ──────────────
# This is the core of micrograd. Understand this and backprop
# is never magic again.

class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0          # dLoss/dself — starts at 0
        self._backward = lambda: None  # filled in by each op
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')

        def _backward():
            # Gradient of addition: both inputs get the full upstream gradient
            # ∂(a+b)/∂a = 1, ∂(a+b)/∂b = 1
            # By chain rule: ∂L/∂a = ∂L/∂out * ∂out/∂a = out.grad * 1
            self.grad  += out.grad
            other.grad += out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')

        def _backward():
            # ∂(a*b)/∂a = b, ∂(a*b)/∂b = a
            self.grad  += other.data * out.grad
            other.grad += self.data  * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), 'tanh')

        def _backward():
            # ∂tanh(x)/∂x = 1 - tanh(x)^2
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        return out

    def relu(self):
        out = Value(max(0, self.data), (self,), 'relu')

        def _backward():
            # ∂relu(x)/∂x = 1 if x>0 else 0
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        # Topological sort so we process nodes in correct order
        topo, visited = [], set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)

        self.grad = 1.0  # dLoss/dLoss = 1 (seed)
        for node in reversed(topo):
            node._backward()


# ── SECTION 4: Verify with a small computation ────────────────
# Forward pass: L = tanh(a*b + c)
a = Value(2.0, label='a')
b = Value(3.0, label='b')
c = Value(1.0, label='c')

ab = a * b       # 6.0
ab.label = 'a*b'
z  = ab + c      # 7.0
z.label = 'z'
L  = z.tanh()    # tanh(7) ≈ 0.9999834
L.label = 'L'

print(f"\nForward: L = tanh(a*b + c) = {L.data:.7f}")

# Backward pass
L.backward()

print(f"\nGradients after backward():")
print(f"  dL/da = {a.grad:.7f}")
print(f"  dL/db = {b.grad:.7f}")
print(f"  dL/dc = {c.grad:.7f}")

# Verify numerically
def fwd(a_, b_, c_): return math.tanh(a_*b_ + c_)
h = 1e-5
print(f"\nNumerical check:")
print(f"  dL/da ≈ {(fwd(a.data+h, b.data, c.data) - fwd(a.data, b.data, c.data))/h:.7f}")
print(f"  dL/db ≈ {(fwd(a.data, b.data+h, c.data) - fwd(a.data, b.data, c.data))/h:.7f}")
print(f"  dL/dc ≈ {(fwd(a.data, b.data, c.data+h) - fwd(a.data, b.data, c.data))/h:.7f}")
# These should match the backward() values.


# ── SECTION 5: A one-neuron network ───────────────────────────
# neuron: output = tanh(w1*x1 + w2*x2 + b)
# This is the atomic unit of every neural net.

x1 = Value(2.0, label='x1')   # input 1
x2 = Value(0.0, label='x2')   # input 2
w1 = Value(-3.0, label='w1')  # weight 1 (learned)
w2 = Value(1.0,  label='w2')  # weight 2 (learned)
b  = Value(6.88, label='b')   # bias (learned)

out = (x1*w1 + x2*w2 + b).tanh()
out.backward()

print(f"\nNeuron output: {out.data:.6f}")
print(f"dL/dw1 = {w1.grad:.6f}  ← this is what gradient descent uses")
print(f"dL/dw2 = {w2.grad:.6f}")

# Gradient descent step (learning rate = 0.1):
# w1.data -= 0.1 * w1.grad  → moves w1 to reduce loss
# That's ALL of training. Everything else is scale.


# ── WHAT TO DO NEXT ───────────────────────────────────────────
# 1. Extend this: add __pow__, exp(), log() with correct _backward
# 2. Watch Karpathy's micrograd video (videos/01_micrograd_backprop.mp4)
# 3. Open repos/micrograd/micrograd/engine.py — compare to yours
# 4. Move to 02_language_modeling.py
