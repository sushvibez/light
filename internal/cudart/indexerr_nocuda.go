//go:build nocuda || !cgo

package cudart

import "errors"

// ErrIndexOutOfRange: see indexerr.go (CUDA builds).
var ErrIndexOutOfRange = errors.New("cuda: an index op saw an out-of-range index")

func IndexErrorPtr() uintptr { return 0 }
func IndexCheckSync() bool   { return false }
func CheckIndexError() error { return nil }
