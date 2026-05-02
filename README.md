# micrograd-from-scratch

A ground-up implementation of a scalar-valued autograd engine and neural network, built by following Andrej Karpathy's *Neural Networks: Zero to Hero* lecture series. The goal of this project is to deeply understand the mathematical and computational foundations of modern deep learning — backpropagation, automatic differentiation, and gradient-based optimization — without relying on any high-level ML frameworks.

> This is an active learning project. Implementation is ongoing as I progress through the lecture series.

---

## Motivation

Most practitioners use PyTorch or TensorFlow as black boxes. This project is my attempt to open that box — to understand not just *how* to use these tools, but *why* they work, from first principles. This foundation is essential for original research, where understanding the internals of gradient flow and optimization is not optional.

---

## What Is Implemented

### `Value` — Scalar Autograd Engine

A `Value` object wraps a single floating-point number and tracks every operation performed on it, building a **computational graph** automatically.

```python
from micrograd import Value

x1 = Value(2.0, label='x1')
w1 = Value(-3.0, label='w1')
b  = Value(6.7, label='b')

n = x1 * w1 + b
out = n.tanh()

out.backward()   # computes gradients for all nodes in the graph

print(x1.grad)   # ∂out/∂x1
print(w1.grad)   # ∂out/∂w1
```

**Supported operations:**

| Operation | Method | Gradient Rule |
|-----------|--------|---------------|
| Addition | `__add__` | Gradient passes through (×1) |
| Multiplication | `__mul__` | Each input scaled by the other |
| Tanh activation | `tanh()` | `(1 - tanh²) × upstream grad` |

---

### Computational Graph Visualization

Using `graphviz`, the full forward-pass graph can be rendered as an SVG — showing every `Value` node, its data, its gradient, and the operation that produced it.

```python
draw_dot(out)
```

Example output for a single neuron `out = tanh(x1·w1 + x2·w2 + b)`:

```
[x1] ──→ (*) ──→ [x1w1] ──→
                             (+) ──→ [n] ──→ (tanh) ──→ [out]
[w1] ──→ (*) ──→ [x1w1] ──→
[x2] ──→ (*) ──→ [x2w2] ──→
[w2] ──→ (*)    ──────────→
[b]  ───────────────────→
```

---

### Backpropagation via Topological Sort

Rather than calling `.backward()` manually on each node, the engine automatically determines the correct order using a **topological sort** of the computation graph and propagates gradients from output to inputs in one call:

```python
out.backward()  # handles the full graph automatically
```

This mirrors exactly how PyTorch's autograd engine works internally.

---

### Single Neuron Forward Pass

```python
# A single neuron: out = tanh(x1·w1 + x2·w2 + b)
x1, x2 = Value(2.0, label='x1'), Value(0.0, label='x2')
w1, w2 = Value(-3.0, label='w1'), Value(1.0, label='w2')
b = Value(6.7, label='b')

x1w1 = x1 * w1;  x1w1.label = 'x1w1'
x2w2 = x2 * w2;  x2w2.label = 'x2w2'
n = x1w1 + x2w2 + b;  n.label = 'n'
out = n.tanh();  out.label = 'out'

out.backward()
draw_dot(out)
```

---

## Project Structure

```
micrograd-from-scratch/
│
├── micrograd.ipynb       # Main development notebook (all implementations)
├── micrograd.py          # Clean extracted Value class (coming soon)
├── README.md
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/micrograd-from-scratch.git
cd micrograd-from-scratch

pip install graphviz
# Also install the Graphviz system binary: https://graphviz.org/download/
```

Run the notebook:
```bash
jupyter notebook micrograd.ipynb
```

---

## Dependencies

- Python 3.x
- `graphviz` (Python package + system binary)
- `math` (standard library)
- `jupyter` (for notebook)

---

## Roadmap

Progress through Karpathy's *Zero to Hero* series:

- [x] `Value` class with data and `_prev` tracking
- [x] `__add__` and `__mul__` with graph construction
- [x] `draw_dot` computational graph visualization
- [x] Manual backward pass per operation
- [x] `tanh` activation with local gradient
- [x] Automatic backpropagation via topological sort
- [ ] `Neuron`, `Layer`, `MLP` classes
- [ ] Training loop on a dataset
- [ ] Loss function and gradient descent
- [ ] Full MLP trained to convergence

---

## Key Concepts Covered

**Automatic Differentiation** — Every operation on a `Value` stores a `_backward` closure that knows how to compute local gradients. Calling `.backward()` chains these closures in reverse topological order, implementing the chain rule automatically.

**Computational Graph** — The graph of `Value` objects and operations is the same structure PyTorch builds internally. Understanding it is the prerequisite for understanding custom layers, gradient clipping, and debugging NaN gradients in research.

**Topological Sort** — Ensures gradients flow from outputs to inputs in the correct dependency order, so no node accumulates its gradient before all downstream nodes have contributed.

---

## Reference

- Lecture: [Andrej Karpathy — The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0)
- Original micrograd repo: [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)

---

## About

This project is part of my broader effort to build a rigorous foundation in machine learning from first principles, with the goal of conducting original research in deep learning. Understanding autograd at this level — before using PyTorch — ensures that implementation choices in future research are informed, not cargo-culted.
