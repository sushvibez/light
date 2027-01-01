//go:build !(linux && (amd64 || arm64))

package safetensors

import "os"

func adviseSequential(*os.File)        {}
func dropCache(*os.File, int64, int64) {}
func openDirect(string) *os.File       { return nil }
func directUnsupported(error) bool     { return false }
func memAvailable() int64              { return 0 }
