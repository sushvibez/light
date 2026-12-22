package ops_test

import (
	"slices"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// TestReflectionPad2d checks the CPU kernel against PyTorch's
// ReflectionPad2d((2, 1, 1, 2)) on a 3 x 4 plane (values from torch).
func TestReflectionPad2d(t *testing.T) {
	x, _ := tensor.New([]float32{
		0, 1, 2, 3,
		4, 5, 6, 7,
		8, 9, 10, 11,
	}, []int{1, 1, 3, 4}, device.CPU())
	y, err := ops.ReflectionPad2d(x, 2, 1, 1, 2)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{
		6, 5, 4, 5, 6, 7, 6,
		2, 1, 0, 1, 2, 3, 2,
		6, 5, 4, 5, 6, 7, 6,
		10, 9, 8, 9, 10, 11, 10,
		6, 5, 4, 5, 6, 7, 6,
		2, 1, 0, 1, 2, 3, 2,
	}
	if !slices.Equal(y.Shape().Dims(), []int{1, 1, 6, 7}) {
		t.Fatalf("shape %v", y.Shape())
	}
	if got := tensor.MustSlice[float32](y); !slices.Equal(got, want) {
		t.Errorf("got %v\nwant %v", got, want)
	}
	if _, err := ops.ReflectionPad2d(x, 4, 0, 0, 0); err == nil {
		t.Error("a pad as wide as the input should fail")
	}
}

// TestPReLU checks per-channel and shared slopes.
func TestPReLU(t *testing.T) {
	cpu := device.CPU()
	x, _ := tensor.New([]float32{-1, 2, -3, 4, -5, 6, -7, 8}, []int{1, 2, 2, 2}, cpu)
	w, _ := tensor.New([]float32{0.5, 0.25}, []int{2}, cpu)
	y, err := ops.PReLU(x, w)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := tensor.MustSlice[float32](y), []float32{-0.5, 2, -1.5, 4, -1.25, 6, -1.75, 8}; !slices.Equal(got, want) {
		t.Errorf("per channel: got %v, want %v", got, want)
	}
	w1, _ := tensor.New([]float32{0.1}, []int{1}, cpu)
	y, err = ops.PReLU(x, w1)
	if err != nil {
		t.Fatal(err)
	}
	a := float32(0.1)
	if got, want := tensor.MustSlice[float32](y), []float32{a * -1, 2, a * -3, 4, a * -5, 6, a * -7, 8}; !slices.Equal(got, want) {
		t.Errorf("shared: got %v, want %v", got, want)
	}
}
