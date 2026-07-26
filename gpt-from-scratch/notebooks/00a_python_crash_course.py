# ============================================================
# NOTEBOOK 00a: Python — Everything You Need for This Project
# Goal: Cover only the Python patterns actually used in ML code.
# Not a full tutorial — just what you'll see in notebooks 01–05.
# ============================================================
#
# Run: python 00a_python_crash_course.py

# ── SECTION 1: List comprehensions ───────────────────────────
# Used everywhere in the pure-math notebooks (01–04).

squares = [x**2 for x in range(6)]
print("squares:", squares)  # [0, 1, 4, 9, 16, 25]

# With condition
evens = [x for x in range(10) if x % 2 == 0]
print("evens:", evens)       # [0, 2, 4, 6, 8]

# Nested — builds a matrix
matrix = [[i*3 + j for j in range(3)] for i in range(3)]
print("matrix:", matrix)     # [[0,1,2],[3,4,5],[6,7,8]]
# You'll use this pattern to build weight matrices in notebook 03.

# ── SECTION 2: Functions as first-class objects ───────────────
# Python functions can be stored in variables and passed around.
# This is how _backward works in notebook 01.

def make_adder(n):
    def adder(x):       # inner function — captures n from outer scope
        return x + n
    return adder        # return the function itself

add5 = make_adder(5)
print("\nadd5(3):", add5(3))   # 8

# Lambda: one-liner function
square = lambda x: x**2
print("square(4):", square(4))  # 16

# Storing a function on an object (used in Value._backward)
class Box:
    def __init__(self):
        self.callback = lambda: None   # default: do nothing

    def set_callback(self, fn):
        self.callback = fn

b = Box()
b.set_callback(lambda: print("callback fired!"))
b.callback()   # prints: callback fired!


# ── SECTION 3: *args, **kwargs, default params ────────────────
def info(name, age=0, *extra, **meta):
    print(f"name={name}, age={age}, extra={extra}, meta={meta}")

info("Sri")                         # age defaults to 0
info("Sri", 25, "tokyo", role="SWE")

# Unpacking with * and **
nums = [1, 2, 3]
print("sum:", sum(nums))
print("max:", max(*nums))           # unpacks list as separate args


# ── SECTION 4: Classes ────────────────────────────────────────
# Python classes are simple. The ML code uses them heavily.

class Vector:
    def __init__(self, data):       # constructor
        self.data = list(data)

    def __repr__(self):             # how it prints
        return f"Vector({self.data})"

    def __add__(self, other):       # v1 + v2
        return Vector([a+b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar):      # v * 3
        return Vector([x*scalar for x in self.data])

    def dot(self, other):
        return sum(a*b for a, b in zip(self.data, other.data))

v1 = Vector([1, 2, 3])
v2 = Vector([4, 5, 6])
print("\nv1:", v1)
print("v1 + v2:", v1 + v2)
print("v1 * 2:", v1 * 2)
print("v1 · v2:", v1.dot(v2))    # 1*4 + 2*5 + 3*6 = 32


# ── SECTION 5: Generators and zip/enumerate ───────────────────
# Used in loops throughout the project.

# zip: iterate two lists together
for a, b in zip([1,2,3], ['a','b','c']):
    print(f"  {a} → {b}")

# enumerate: get index + value
words = ["the", "cat", "sat"]
for i, w in enumerate(words):
    print(f"  [{i}] {w}")

# Generator expression (lazy — doesn't build list in memory)
total = sum(x**2 for x in range(1000000))   # no list built
print("\nsum of squares (0..999999):", total)


# ── SECTION 6: File I/O (you'll use this to load text data) ───
import os
import pickle

# Writing and reading text
with open("/tmp/test_text.txt", "w") as f:
    f.write("hello world\nline 2\n")

with open("/tmp/test_text.txt", "r") as f:
    content = f.read()
print("\nFile content:", repr(content))

# Reading line by line
with open("/tmp/test_text.txt", "r") as f:
    for line in f:
        print("  line:", repr(line.rstrip()))

# Pickle: save/load Python objects (used for meta.pkl in nanoGPT)
data = {"vocab_size": 65, "itos": {0: "\n", 1: " ", 2: "!"}}
with open("/tmp/test.pkl", "wb") as f:
    pickle.dump(data, f)

with open("/tmp/test.pkl", "rb") as f:
    loaded = pickle.load(f)
print("Loaded pickle:", loaded)


# ── SECTION 7: collections.defaultdict ───────────────────────
# Used in bigram model (notebook 02).
from collections import defaultdict

# Regular dict: KeyError if key missing
# defaultdict: auto-creates with a default value
counts = defaultdict(int)      # default = 0
for char in "hello world":
    counts[char] += 1
print("\nChar counts:", dict(counts))

# Nested defaultdict
bigrams = defaultdict(lambda: defaultdict(int))
text = "abracadabra"
for a, b in zip(text, text[1:]):
    bigrams[a][b] += 1
print("Bigrams of 'a':", dict(bigrams['a']))


# ── SECTION 8: math module ────────────────────────────────────
import math

print(f"\nmath.exp(1)    = {math.exp(1):.6f}")   # e = 2.71828...
print(f"math.log(2.71) = {math.log(2.71):.6f}")  # natural log
print(f"math.sqrt(2)   = {math.sqrt(2):.6f}")
print(f"math.tanh(0.5) = {math.tanh(0.5):.6f}")
print(f"math.inf       = {math.inf}")             # used in causal mask

# These are the EXACT functions used in the backward passes in notebook 01.

# ── SECTION 9: random (used for weight init) ─────────────────
import random
random.seed(42)   # reproducibility — same seed = same random numbers

weights = [random.gauss(0, 0.02) for _ in range(5)]  # normal distribution
print("\nRandom weights (Gaussian, mean=0, std=0.02):")
print([f"{w:.4f}" for w in weights])

# random.random() → uniform [0, 1)
print("Uniform samples:", [f"{random.random():.3f}" for _ in range(5)])
