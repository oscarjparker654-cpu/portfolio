# CUDA LLM library

<!-- One or two sentences: what this is and why you built it. -->

## What it does

<!-- The main pieces, e.g.:
- Matrix type with GPU memory, gradients and Adam state
- Autograd: each op records its inputs and a backward function; backward() walks the graph in reverse
- Ops: matrix multiply (cuBLAS), add, transpose, softmax, ReLU, layer norm, causal mask, attention, cross-entropy, MSE
- Adam optimizer
- Arena allocator: one GPU block reused every training step
- Character-level tokenizer
-->

## How it works

<!-- A short explanation of the parts you are proudest of (autograd, the arena, attention backward, ...). -->

## Build and run

```
make ARCH=sm_86
./train input.txt
```

`examples/train.c` trains a small one-layer attention model on any text file and prints the loss every 1,000 steps.

## Results

<!-- e.g. loss curve, what text it learned to produce, speed. -->

## Files

```
src/gpu.cu, src/gpu.h          the library: matrices, kernels, autograd, Adam
src/tokenizer.c, tokenizer.h    character-level tokenizer
examples/train.c                example training loop
```

## What I learned / next steps

<!-- Optional. -->
