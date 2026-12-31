//go:build !js && !nowebgpu

package webgpu_test

import "testing"

// logAdapter: natively the adapter name and backend are logged from wgpudev.
func logAdapter(*testing.T) {}
