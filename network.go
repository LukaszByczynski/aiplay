package main

import (
	"fmt"
	"math"
)

// NeuralNetwork represents a simple feedforward neural network
type NeuralNetwork struct {
	InputNodes  int
	HiddenNodes int
	OutputNodes int
	WeightsIH   *Matrix // Input to Hidden weights
	WeightsHO   *Matrix // Hidden to Output weights
	BiasH       *Matrix // Hidden layer bias
	BiasO       *Matrix // Output layer bias
	LearningRate float64
}

// NewNeuralNetwork creates a new neural network
func NewNeuralNetwork(inputNodes, hiddenNodes, outputNodes int) *NeuralNetwork {
	nn := &NeuralNetwork{
		InputNodes:   inputNodes,
		HiddenNodes:  hiddenNodes,
		OutputNodes:  outputNodes,
		WeightsIH:    NewMatrix(hiddenNodes, inputNodes),
		WeightsHO:    NewMatrix(outputNodes, hiddenNodes),
		BiasH:        NewMatrix(hiddenNodes, 1),
		BiasO:        NewMatrix(outputNodes, 1),
		LearningRate: 0.1,
	}

	// Initialize weights randomly
	nn.WeightsIH.Randomize()
	nn.WeightsHO.Randomize()
	nn.BiasH.Randomize()
	nn.BiasO.Randomize()

	return nn
}

// FeedForward performs forward propagation
func (nn *NeuralNetwork) FeedForward(inputArray []float64) *Matrix {
	// Convert input to matrix
	inputs := NewMatrix(len(inputArray), 1)
	for i := 0; i < len(inputArray); i++ {
		inputs.Data[i][0] = inputArray[i]
	}

	// Calculate hidden layer
	hidden := Multiply(nn.WeightsIH, inputs)
	hidden.Add(nn.BiasH)
	hidden.Map(Sigmoid)

	// Calculate output layer
	output := Multiply(nn.WeightsHO, hidden)
	output.Add(nn.BiasO)
	output.Map(Sigmoid)

	return output
}

// Train trains the network with backpropagation
func (nn *NeuralNetwork) Train(inputArray []float64, targetArray []float64) {
	// Convert input to matrix
	inputs := NewMatrix(len(inputArray), 1)
	for i := 0; i < len(inputArray); i++ {
		inputs.Data[i][0] = inputArray[i]
	}

	// Convert target to matrix
	targets := NewMatrix(len(targetArray), 1)
	for i := 0; i < len(targetArray); i++ {
		targets.Data[i][0] = targetArray[i]
	}

	// Forward pass - calculate hidden layer
	hidden := Multiply(nn.WeightsIH, inputs)
	hidden.Add(nn.BiasH)
	hidden.Map(Sigmoid)

	// Forward pass - calculate output layer
	outputs := Multiply(nn.WeightsHO, hidden)
	outputs.Add(nn.BiasO)
	outputs.Map(Sigmoid)

	// Calculate output errors
	outputErrors := targets.Copy()
	outputErrors.Subtract(outputs)

	// Calculate output gradients
	outputGradients := outputs.Copy()
	outputGradients.Map(SigmoidDerivative)
	outputGradients = HadamardProduct(outputGradients, outputErrors)
	outputGradients.Scale(nn.LearningRate)

	// Calculate hidden->output deltas
	hiddenT := hidden.Transpose()
	weightsHODeltas := Multiply(outputGradients, hiddenT)

	// Adjust hidden->output weights
	nn.WeightsHO.Add(weightsHODeltas)
	nn.BiasO.Add(outputGradients)

	// Calculate hidden errors
	weightsHOT := nn.WeightsHO.Transpose()
	hiddenErrors := Multiply(weightsHOT, outputErrors)

	// Calculate hidden gradients
	hiddenGradients := hidden.Copy()
	hiddenGradients.Map(SigmoidDerivative)
	hiddenGradients = HadamardProduct(hiddenGradients, hiddenErrors)
	hiddenGradients.Scale(nn.LearningRate)

	// Calculate input->hidden deltas
	inputsT := inputs.Transpose()
	weightsIHDeltas := Multiply(hiddenGradients, inputsT)

	// Adjust input->hidden weights
	nn.WeightsIH.Add(weightsIHDeltas)
	nn.BiasH.Add(hiddenGradients)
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
