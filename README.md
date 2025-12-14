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

The network supports multiple hidden layers. Default configuration:

- **Input Layer**: 784 neurons (28x28 pixels)
- **Hidden Layer 1**: 128 neurons with ReLU activation
- **Hidden Layer 2**: 64 neurons with ReLU activation
- **Hidden Layer 3**: 32 neurons with ReLU activation
- **Output Layer**: 10 neurons (digits 0-9) with Sigmoid activation

**Key Features for Deep Networks**:
- Xavier weight initialization to prevent vanishing gradients
- ReLU activation in hidden layers (faster training, no gradient saturation)
- Sigmoid activation only in output layer (for probability-like outputs)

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

You can modify the network architecture in `main.go`:
```go
// Add or remove hidden layers by modifying the layers slice
layers := []int{784, 128, 64, 32, 10}  // Input, hidden layers, output
// Or use fewer layers: []int{784, 128, 10}
// Or more layers: []int{784, 256, 128, 64, 32, 10}

nn := NewNeuralNetwork(layers)
nn.LearningRate = 0.1                  // Adjust learning rate
epochs := 5                            // Change number of epochs
```
