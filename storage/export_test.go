package storage

import "github.com/sushvibez/light/dtype"

// NewTrackedCPUForTest is a CPU storage with a refcounted release callback,
// the kind Track attaches a cleanup to (a CUDA allocation in practice).
func NewTrackedCPUForTest(dt dtype.DType, nelems int, release func()) *Storage {
	s := NewCPU(dt, nelems)
	s.release = release
	return s
}
