# Simple Neural Network for MNIST

A simple, modular neural network implementation in Go for training on the MNIST dataset, built from scratch without external machine learning libraries.

## Features

- Pure Go implementation (no external ML libraries)
- Modular architecture with separate components
- Feedforward neural network with backpropagation
- Configurable network architecture (784 -> 128 -> 10)
- Training progress monitoring

## Project Structure

```
.
├── matrix.go   # Matrix operations and math utilities
├── network.go  # Neural network implementation
├── mnist.go    # MNIST data loader
└── main.go     # Training script
```

## Setup

1. Create a `data` directory:
```bash
mkdir data
```

2. Download MNIST dataset from http://yann.lecun.com/exdb/mnist/:
   - train-images-idx3-ubyte.gz
   - train-labels-idx1-ubyte.gz
   - t10k-images-idx3-ubyte.gz
   - t10k-labels-idx1-ubyte.gz

3. Extract the files:
```bash
cd data
gunzip *.gz
cd ..
```

## Usage

Run the training:
```bash
go run .
```

## Network Architecture

- **Input Layer**: 784 neurons (28x28 pixels)
- **Hidden Layer**: 128 neurons with sigmoid activation
- **Output Layer**: 10 neurons (digits 0-9) with sigmoid activation

## Training Parameters

- Learning rate: 0.1
- Epochs: 5
- Batch size: 100
- Optimizer: Stochastic Gradient Descent (SGD)

## Expected Results

After 5 epochs, the network typically achieves:
- Training accuracy: ~95%
- Test accuracy: ~93%

## Customization

You can modify the network parameters in `main.go`:
```go
nn := NewNeuralNetwork(784, 128, 10)  // Change hidden layer size
nn.LearningRate = 0.1                  // Adjust learning rate
epochs := 5                            // Change number of epochs
```
