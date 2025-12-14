package main

import (
	"math"
	"math/rand"
)

// Matrix represents a 2D matrix
type Matrix struct {
	Rows, Cols int
	Data       [][]float64
}

// NewMatrix creates a new matrix with given dimensions
func NewMatrix(rows, cols int) *Matrix {
	data := make([][]float64, rows)
	for i := range data {
		data[i] = make([]float64, cols)
	}
	return &Matrix{Rows: rows, Cols: cols, Data: data}
}

// Randomize fills the matrix with random values between -1 and 1
func (m *Matrix) Randomize() {
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] = rand.Float64()*2 - 1
		}
	}
}

// RandomizeXavier uses Xavier initialization for better deep network training
func (m *Matrix) RandomizeXavier() {
	limit := math.Sqrt(6.0 / float64(m.Rows+m.Cols))
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] = (rand.Float64()*2 - 1) * limit
		}
	}
}

// Multiply performs matrix multiplication
func Multiply(a, b *Matrix) *Matrix {
	if a.Cols != b.Rows {
		panic("Matrix dimensions don't match for multiplication")
	}
	result := NewMatrix(a.Rows, b.Cols)
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < b.Cols; j++ {
			sum := 0.0
			for k := 0; k < a.Cols; k++ {
				sum += a.Data[i][k] * b.Data[k][j]
			}
			result.Data[i][j] = sum
		}
	}
	return result
}

// Add adds a matrix or scalar to this matrix
func (m *Matrix) Add(other *Matrix) {
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] += other.Data[i][j]
		}
	}
}

// Scale multiplies every element by a scalar
func (m *Matrix) Scale(scalar float64) {
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] *= scalar
		}
	}
}

// Subtract subtracts another matrix from this matrix
func (m *Matrix) Subtract(other *Matrix) {
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] -= other.Data[i][j]
		}
	}
}

// Transpose returns the transpose of the matrix
func (m *Matrix) Transpose() *Matrix {
	result := NewMatrix(m.Cols, m.Rows)
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			result.Data[j][i] = m.Data[i][j]
		}
	}
	return result
}

// Map applies a function to every element
func (m *Matrix) Map(fn func(float64) float64) {
	for i := 0; i < m.Rows; i++ {
		for j := 0; j < m.Cols; j++ {
			m.Data[i][j] = fn(m.Data[i][j])
		}
	}
}

// HadamardProduct performs element-wise multiplication
func HadamardProduct(a, b *Matrix) *Matrix {
	result := NewMatrix(a.Rows, a.Cols)
	for i := 0; i < a.Rows; i++ {
		for j := 0; j < a.Cols; j++ {
			result.Data[i][j] = a.Data[i][j] * b.Data[i][j]
		}
	}
	return result
}

// Copy creates a deep copy of the matrix
func (m *Matrix) Copy() *Matrix {
	result := NewMatrix(m.Rows, m.Cols)
	for i := 0; i < m.Rows; i++ {
		copy(result.Data[i], m.Data[i])
	}
	return result
}

// Sigmoid activation function
func Sigmoid(x float64) float64 {
	return 1.0 / (1.0 + math.Exp(-x))
}

// SigmoidDerivative is the derivative of sigmoid
func SigmoidDerivative(x float64) float64 {
	return x * (1 - x)
}

// ReLU activation function
func ReLU(x float64) float64 {
	if x > 0 {
		return x
	}
	return 0
}

// ReLUDerivative is the derivative of ReLU
func ReLUDerivative(x float64) float64 {
	if x > 0 {
		return 1
	}
	return 0
}
