package main

import (
	"fmt"
	"math"
)

// NeuralNetwork represents a feedforward neural network with multiple layers
type NeuralNetwork struct {
	Layers              []int     // Size of each layer (including input and output)
	Weights             []*Matrix // Weights between layers
	Biases              []*Matrix // Biases for each layer (except input)
	LearningRate        float64
	InitialLearningRate float64 // Store initial learning rate for decay
	DecayRate           float64 // Learning rate decay factor (0 = no decay, 0.1 = 10% decay)
}

// // applyActivation applies the appropriate activation function based on layer
// func applyActivation(layer *Matrix, layerIndex int, isOutp) {
// 	isOutputLayer := layerIndex == len(nn.Weights)-1
// 	if isOutputLayer {
// 		layer.Map(Sigmoid)
// 	} else {
// 		layer.Map(ReLU)
// 	}
// }

// NewNeuralNetwork creates a new neural network with specified layer sizes
// Example: NewNeuralNetwork([]int{784, 128, 64, 10}) creates a network with:
// - Input layer: 784 nodes
// - Hidden layer 1: 128 nodes
// - Hidden layer 2: 64 nodes
// - Output layer: 10 nodes
// Uses ReLU activation for hidden layers and Sigmoid for output layer
func NewNeuralNetwork(layers []int) *NeuralNetwork {
	if len(layers) < 2 {
		panic("Network must have at least input and output layers")
	}

	nn := &NeuralNetwork{
		Layers:              layers,
		Weights:             make([]*Matrix, len(layers)-1),
		Biases:              make([]*Matrix, len(layers)-1),
		LearningRate:        0.1,
		InitialLearningRate: 0.1,
		DecayRate:           0.0,
	}

	// Initialize weights and biases for each connection between layers
	for i := 0; i < len(layers)-1; i++ {
		nn.Weights[i] = NewMatrix(layers[i+1], layers[i])
		nn.Biases[i] = NewMatrix(layers[i+1], 1)

		// Use Xavier initialization for better deep network training
		nn.Weights[i].RandomizeXavier()
		nn.Biases[i].Randomize()
		nn.Biases[i].Scale(0.01) // Small bias initialization
	}

	return nn
}

// FeedForward performs forward propagation through all layers
func (nn *NeuralNetwork) FeedForward(inputArray []float64) *Matrix {
	activation := NewMatrix(len(inputArray), 1)
	for i := 0; i < len(inputArray); i++ {
		activation.Data[i][0] = inputArray[i]
	}

	for i := 0; i < len(nn.Weights); i++ {
		activation = Multiply(nn.Weights[i], activation)
		activation.Add(nn.Biases[i])
		applyActivation(activation, i)
	}

	return activation
}

func toMatrix(data []float64) *Matrix {
	matrix := NewMatrix(len(data), 1)
	for i := 0; i < len(data); i++ {
		matrix.Data[i][0] = data[i]
	}
	return matrix
}

// Train trains the network with backpropagation
func (nn *NeuralNetwork) Train(inputArray []float64, targetArray []float64) {
	inputs := toMatrix(inputArray)
	targets := toMatrix(targetArray)

	// Forward pass - store all activations and pre-activations
	activations := make([]*Matrix, len(nn.Layers))
	zValues := make([]*Matrix, len(nn.Layers)-1)
	activations[0] = inputs

	for i := 0; i < len(nn.Weights); i++ {
		z := Multiply(nn.Weights[i], activations[i])
		z.Add(nn.Biases[i])
		zValues[i] = z.Copy()
		applyActivation(z, i, true)
		activations[i+1] = z
	}

	// Backward pass - backpropagate errors
	deltas := make([]*Matrix, len(nn.Layers)-1)

	// Calculate output layer delta (uses sigmoid)
	outputIdx := len(activations) - 1
	outputError := targets.Copy()
	outputError.Subtract(activations[outputIdx])

	outputGradient := activations[outputIdx].Copy()
	outputGradient.Map(SigmoidDerivative)
	deltas[len(deltas)-1] = HadamardProduct(outputError, outputGradient)

	// Backpropagate deltas through hidden layers (uses ReLU)
	for i := len(nn.Weights) - 2; i >= 0; i-- {
		weightsT := nn.Weights[i+1].Transpose()
		error := Multiply(weightsT, deltas[i+1])

		// Use ReLU derivative for hidden layers
		gradient := zValues[i].Copy()
		gradient.Map(ReLUDerivative)
		deltas[i] = HadamardProduct(error, gradient)
	}

	// Update weights and biases for all layers
	for i := 0; i < len(nn.Weights); i++ {
		// Scale delta by learning rate
		scaledDelta := deltas[i].Copy()
		scaledDelta.Scale(nn.LearningRate)

		// Calculate weight updates
		activationT := activations[i].Transpose()
		weightDeltas := Multiply(scaledDelta, activationT)

		// Update weights and biases
		nn.Weights[i].Add(weightDeltas)
		nn.Biases[i].Add(scaledDelta)
	}
}

// Predict returns the index of the highest output value
func (nn *NeuralNetwork) Predict(inputArray []float64) int {
	output := nn.FeedForward(inputArray)
	maxIndex := 0
	maxValue := output.Data[0][0]

	for i := 1; i < output.Rows; i++ {
		if output.Data[i][0] > maxValue {
			maxValue = output.Data[i][0]
			maxIndex = i
		}
	}

	return maxIndex
}

// DecayLearningRate reduces the learning rate by the decay factor
func (nn *NeuralNetwork) DecayLearningRate() {
	if nn.DecayRate > 0 {
		nn.LearningRate *= (1.0 - nn.DecayRate)
	}
}

// ResetLearningRate resets learning rate to initial value
func (nn *NeuralNetwork) ResetLearningRate() {
	nn.LearningRate = nn.InitialLearningRate
}

// TestAccuracy tests the network on a dataset
func (nn *NeuralNetwork) TestAccuracy(images [][]float64, labels []int) float64 {
	correct := 0
	for i := 0; i < len(images); i++ {
		prediction := nn.Predict(images[i])
		if prediction == labels[i] {
			correct++
		}
	}
	accuracy := float64(correct) / float64(len(images)) * 100
	return math.Round(accuracy*100) / 100
}

// PrintProgress prints training progress
func PrintProgress(epoch, totalEpochs int, accuracy float64) {
	fmt.Printf("Epoch %d/%d - Accuracy: %.2f%%\n", epoch, totalEpochs, accuracy)
}
