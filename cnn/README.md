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

Work in progress. All the layers and their gradients are written. The training loop in `main` is currently commented out while I check the backward pass, and the input is a small generated test image. The next step is to train on images decoded with my [PNG decoder](../png-decoder).
