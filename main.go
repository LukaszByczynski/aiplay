package main

import (
	"fmt"
	"math/rand"
	"time"
)

func main() {
	fmt.Println("Simple Neural Network for MNIST")
	fmt.Println("================================\n")
	rand.Seed(time.Now().UnixNano())

	// Load MNIST data
	fmt.Println("Loading MNIST data...")
	data, err := LoadMNIST(
		"data/train-images-idx3-ubyte",
		"data/train-labels-idx1-ubyte",
		"data/t10k-images-idx3-ubyte",
		"data/t10k-labels-idx1-ubyte",
	)
	if err != nil {
		fmt.Printf("Error loading MNIST data: %v\n", err)
		return
	}

	fmt.Printf("Loaded %d training images\n", len(data.TrainImages))
	fmt.Printf("Loaded %d test images\n\n", len(data.TestImages))

	// Create NN
	// Input: 784 pixels (28x28)
	// Hidden layers: 128, 64, 32
	// Output: 10 classes (0-9)
	layers := []int{784, 128, 64, 32, 10}
	fmt.Printf("Creating neural network: ")
	nn := NewNeuralNetwork(
		layers, 0.1, 0.1)

	// Training parameters
	epochs := 5
	batchSize := 100
	numBatches := len(data.TrainImages) / batchSize

	fmt.Printf("Training for %d epochs...\n\n", epochs)

	// Training loop
	for epoch := 1; epoch <= epochs; epoch++ {
		startTime := time.Now()

		// Shuffle training data
		indices := rand.Perm(len(data.TrainImages))

		// Train on batches
		for batch := 0; batch < numBatches; batch++ {
			for i := 0; i < batchSize; i++ {
				idx := indices[batch*batchSize+i]
				image := data.TrainImages[idx]
				label := data.TrainLabels[idx]
				target := CreateOneHot(label, 10)
				nn.Train(image, target)
			}

			// Print progress during epoch
			if (batch+1)%100 == 0 {
				fmt.Printf("Batch %d/%d\n", batch+1, numBatches)
			}
		}

		// Test accuracy after each epoch
		trainAccuracy := nn.TestAccuracy(
			data.TrainImages[:1000],
			data.TrainLabels[:1000])
		testAccuracy := nn.TestAccuracy(
			data.TestImages,
			data.TestLabels)
		elapsed := time.Since(startTime)

		fmt.Printf("Epoch %d/%d - LR: %.4f - Train: %.2f%% - Test: %.2f%% - Time: %.2fs\n\n",
			epoch, epochs, nn.LearningRate, trainAccuracy, testAccuracy, elapsed.Seconds())

		// Decay learning rate after each epoch
		nn.DecayLearningRate()
	}

	fmt.Println("Training complete!")

	// Final test
	fmt.Println("\nFinal Test Results:")
	finalAccuracy := nn.TestAccuracy(
		data.TestImages,
		data.TestLabels)
	fmt.Printf("Test Accuracy: %.2f%%\n", finalAccuracy)

	// Show some predictions
	fmt.Println("\nSample Predictions:")
	for i := 0; i < 10; i++ {
		prediction := nn.Predict(data.TestImages[i])
		actual := data.TestLabels[i]
		status := "✓"
		if prediction != actual {
			status = "✗"
		}
		fmt.Printf("%s Predicted: %d, Actual: %d\n", status, prediction, actual)
	}
}
