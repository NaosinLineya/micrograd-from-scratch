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
x1 = Value(2.0, label='x1')
w1 = Value(-3.0, label='w1')
b  = Value(6.7, label='b')

n = x1 * w1 + b
out = n.tanh()

out.backward()   # computes gradients for all nodes automatically

print(x1.grad)   # ∂out/∂x1
print(w1.grad)   # ∂out/∂w1
```

**Supported operations:**

| Operation | Method | Notes |
|-----------|--------|-------|
| Addition | `__add__`, `__radd__` | Gradient passes through |
| Multiplication | `__mul__`, `__rmul__` | Each input scaled by the other |
| Subtraction | `__sub__` | Built on `__add__` and `__neg__` |
| Division | `__truediv__` | Built on `__mul__` and `__pow__` |
| Power | `__pow__` | Supports int and float exponents |
| Negation | `__neg__` | Built on `__mul__` |
| Exponent | `exp()` | e^x with correct gradient |
| Tanh | `tanh()` | Activation function with local gradient |

---

### Automatic Backpropagation

Rather than calling `.backward()` manually on each node, the engine automatically determines the correct order using a **topological sort** of the computation graph and propagates gradients from output to inputs in one call:

```python
out.backward()  # handles the full graph automatically
```

This mirrors exactly how PyTorch's autograd engine works internally.

---

### Computational Graph Visualization

Using `graphviz`, the full forward-pass graph is rendered as an SVG — showing every `Value` node, its data, its gradient, and the operation that produced it.

```python
draw_dot(out)
```

---

### Single Neuron Forward Pass

```python
x1, x2 = Value(2.0, label='x1'), Value(0.0, label='x2')
w1, w2 = Value(-3.0, label='w1'), Value(1.0, label='w2')
b = Value(6.8813735870195432, label='b')

x1w1 = x1 * w1;       x1w1.label = 'x1w1'
x2w2 = x2 * w2;       x2w2.label = 'x2w2'
n = x1w1 + x2w2 + b;  n.label = 'n'

# tanh expanded manually using implemented operations
e = (2 * n).exp()
out = (e - 1) / (e + 1)
out.label = 'out'

out.backward()
draw_dot(out)
```

This verifies that the manually expanded form of `tanh` produces identical gradients to the built-in `tanh()` method — confirming all operation gradients are correct.

---

### `Neuron` Class

A single artificial neuron with random weight initialization:

```python
n = Neuron(2)        # 2 inputs
n([2.0, 3.0])        # returns a single Value
```

Computes: `out = tanh(w0*x0 + w1*x1 + b)`

Weights and bias are initialized with `random.uniform(-1, 1)` to break symmetry and avoid tanh saturation at initialization.

---

### `Layer` Class (in progress)

A layer of neurons where every neuron receives the same input and produces its own output:

```python
l = Layer(2, 3)      # 2 inputs, 3 neurons
l([2.0, 3.0])        # returns a list of 3 Values
```

```
x0 ──┬──→ [neuron 0] ──→ out0
     ├──→ [neuron 1] ──→ out1
     └──→ [neuron 2] ──→ out2
```

---

## Project Structure

```
micrograd-from-scratch/
│
├── micrograd.ipynb       # Main development notebook
├── README.md
├── .gitignore
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/NaosinLineya/micrograd-from-scratch.git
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
- `math`, `random` (standard library)
- `jupyter`

---

## Roadmap

- [x] `Value` class with data and `_prev` graph tracking
- [x] `__add__` and `__mul__` with backward pass
- [x] `__sub__`, `__neg__`, `__truediv__`, `__pow__` with backward pass
- [x] `exp()` and `tanh()` activation with backward pass
- [x] `__rmul__`, `__radd__` for mixed int/Value operations
- [x] Computational graph visualization via `draw_dot`
- [x] Automatic backpropagation via topological sort
- [x] `Neuron` class with random initialization
- [x] `Layer` class with forward pass
- [ ] `Layer` — parameters method for gradient access
- [ ] `MLP` class (multi-layer perceptron)
- [ ] Loss function
- [ ] Training loop with gradient descent
- [ ] Full MLP trained to convergence on a dataset

---

## Key Concepts Covered

**Automatic Differentiation** — Every operation on a `Value` stores a `_backward` closure that knows how to compute local gradients. Calling `.backward()` chains these closures via the chain rule automatically.

**Operator Overloading** — Python's dunder methods (`__add__`, `__mul__`, etc.) allow `Value` objects to behave like numbers while secretly building a computation graph behind the scenes.

**Topological Sort** — Ensures gradients flow from outputs to inputs in the correct dependency order before any node accumulates its gradient.

**Weight Initialization** — Random uniform initialization in [-1, 1] ensures neurons start different from each other and avoids tanh saturation at the first forward pass.

---

## Reference

- Lecture: [Andrej Karpathy — The spelled-out intro to neural networks and backpropagation](https://www.youtube.com/watch?v=VMj-3S1tku0)
- Original micrograd repo: [github.com/karpathy/micrograd](https://github.com/karpathy/micrograd)

---

## About

This project is part of my broader effort to build a rigorous foundation in machine learning from first principles, with the goal of conducting original research in deep learning. Understanding autograd at this level — before using frameworks like PyTorch — ensures that implementation choices in future research are informed rather than cargo-culted.