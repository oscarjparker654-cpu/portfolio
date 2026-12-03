# CUDA LLM library

A small deep-learning library I wrote myself, from scratch, in C and CUDA. I built it to understand what frameworks like PyTorch actually do underneath: how tensors live on the GPU, how autograd walks the graph backwards, and how each kernel and its backward pass are written.

## What it does

- **Matrix type** with GPU memory for its values and gradients, plus Adam state (`m`, `v`)
- **Reverse-mode autograd**: every op records its inputs and a backward function, and `backward()` walks the graph in reverse
- **Ops, each with a hand-written backward pass**: add, transpose, scalar divide and add, softmax, cross-entropy, MSE, ReLU, layer norm, causal mask, element-wise multiply, and batched attention
- **Matrix multiply** calls NVIDIA's cuBLAS library; everything else is my own CUDA code
- **Adam optimizer** as a GPU kernel
- **Arena allocator**: one GPU memory block, reused every training step
- **Character-level tokenizer**

## How it works

**Autograd.** Each `Matrix` stores pointers to the (up to two) matrices that produced it and a `backward` function. Calling `backward(loss)` visits the graph in reverse order and each op passes its gradient back to its inputs.

**Arena allocator.** Before `arena_init`, weights get normal `cudaMalloc` memory. After it, every intermediate matrix in the training loop takes its values and gradients from one large pre-allocated block. At the end of a step, `free_graph` resets the arena so the next step reuses the same memory. This means there are no `cudaMalloc`/`cudaFree` calls inside the training loop.

**Attention.** `attention()` computes the scores, causal mask, softmax and weighted sum of values in batched form, with a backward pass for each step.

## Build and run

```
make ARCH=sm_86        # sm_86 = RTX 30xx, sm_80 = A100
./train input.txt
```

`examples/train.c` trains a small one-layer attention language model (embeddings, positional embeddings, one attention block, a ReLU layer and a softmax output) on any text file and prints the average loss every 1,000 steps. I trained it on my own RTX 3070.

## Files

```
src/gpu.cu, src/gpu.h          the library: matrices, kernels, autograd, Adam, arena
src/tokenizer.c, tokenizer.h    character-level tokenizer
examples/train.c                example training loop
```

## Who did what

- **Mine:** the design of the library and all of the maths, worked out by hand: the matrix type, the autograd graph, every forward and backward pass, Adam, the arena allocator and attention. I wrote the first working version of all of it myself.
- **Done with an AI coding assistant (Claude):**
  - Once my version was working but slow, I used Claude to rewrite some parts I had already finished so they would run faster.
  - Help with fixing a few bugs, including writing the two backward kernels for an element-wise multiply op after I had worked out the maths.
  - Setting up the CUDA/cuBLAS build (Makefile and include paths) on Windows.
  - Tidying the tokenizer, and cutting my own test program down into the short `examples/train.c` for this repo.

## Next steps

- Replace the cuBLAS call with my own matrix-multiply kernel
- Port the kernels to AMD HIP/ROCm
- Multi-head attention and stacking several layers
