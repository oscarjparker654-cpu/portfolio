# CNN from scratch in C

A convolutional neural network written from scratch in C, on the CPU, with no machine-learning or maths libraries. It includes both the forward pass and backpropagation, written by hand.

## What it implements

**Forward pass**
- 2D convolution with multiple input and output channels, kernel size and stride
- tanh activation
- flatten
- dense (fully connected) layer
- softmax
- mean squared error loss

**Backward pass**
- gradients for the loss, softmax, tanh and dense layers
- convolution weight gradients and the gradient passed back to the previous layer
- un-flattening the gradient back into image shape
- recursive backpropagation through the layer tree, with gradient-descent weight updates

Each layer is a node in a tree that stores its input, output and weights, so `back_propagate` can walk back from the loss to the input.

## Build

```
make
./cnn
```

## Status

The core maths is complete: every layer and its gradient, including the convolution weight and input gradients, is written by hand. The next step is a full training run on real images decoded with my [PNG decoder](../png-decoder); for now `main` runs on a small generated test image, with the training loop switched off while I finish checking the backward pass.
