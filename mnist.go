package main

import (
	"encoding/binary"
	"fmt"
	"os"
)

// MNISTData holds the MNIST dataset
type MNISTData struct {
	TrainImages [][]float64
	TrainLabels []int
	TestImages  [][]float64
	TestLabels  []int
}

// LoadMNIST loads MNIST data from IDX files
func LoadMNIST(trainImagesPath, trainLabelsPath, testImagesPath, testLabelsPath string) (*MNISTData, error) {
	trainImages, err := loadImageFile(trainImagesPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load train images: %v", err)
	}

	trainLabels, err := loadLabelFile(trainLabelsPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load train labels: %v", err)
	}

	testImages, err := loadImageFile(testImagesPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load test images: %v", err)
	}

	testLabels, err := loadLabelFile(testLabelsPath)
	if err != nil {
		return nil, fmt.Errorf("failed to load test labels: %v", err)
	}

	return &MNISTData{
		TrainImages: trainImages,
		TrainLabels: trainLabels,
		TestImages:  testImages,
		TestLabels:  testLabels,
	}, nil
}

// loadImageFile loads MNIST image file in IDX format
func loadImageFile(path string) ([][]float64, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	// Read magic number
	var magic int32
	if err := binary.Read(file, binary.BigEndian, &magic); err != nil {
		return nil, err
	}

	// Read number of images
	var numImages int32
	if err := binary.Read(file, binary.BigEndian, &numImages); err != nil {
		return nil, err
	}

	// Read dimensions
	var rows, cols int32
	if err := binary.Read(file, binary.BigEndian, &rows); err != nil {
		return nil, err
	}
	if err := binary.Read(file, binary.BigEndian, &cols); err != nil {
		return nil, err
	}

	// Read images
	imageSize := int(rows * cols)
	images := make([][]float64, numImages)

	for i := 0; i < int(numImages); i++ {
		imageData := make([]byte, imageSize)
		if _, err := file.Read(imageData); err != nil {
			return nil, err
		}

		// Normalize pixel values to [0, 1]
		images[i] = make([]float64, imageSize)
		for j := 0; j < imageSize; j++ {
			images[i][j] = float64(imageData[j]) / 255.0
		}
	}

	return images, nil
}

// loadLabelFile loads MNIST label file in IDX format
func loadLabelFile(path string) ([]int, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	// Read magic number
	var magic int32
	if err := binary.Read(file, binary.BigEndian, &magic); err != nil {
		return nil, err
	}

	// Read number of labels
	var numLabels int32
	if err := binary.Read(file, binary.BigEndian, &numLabels); err != nil {
		return nil, err
	}

	// Read labels
	labels := make([]int, numLabels)
	labelData := make([]byte, numLabels)
	if _, err := file.Read(labelData); err != nil {
		return nil, err
	}

	for i := 0; i < int(numLabels); i++ {
		labels[i] = int(labelData[i])
	}

	return labels, nil
}

// CreateOneHot creates a one-hot encoded vector
func CreateOneHot(label int, numClasses int) []float64 {
	oneHot := make([]float64, numClasses)
	oneHot[label] = 1.0
	return oneHot
}
