//go:build js

package gpu

import (
	"syscall/js"
	"testing"
)

// TestLostAfterWait checks, on a throwaway browser device (not the one
// Light uses, whose loss would end every later test), that a device lost
// before a wait is seen as lost once the wait returns: Poll relies on it so
// that Synchronize followed by DeviceLost does not report a lost device as
// healthy.
func TestLostAfterWait(t *testing.T) {
	g := js.Global().Get("navigator").Get("gpu")
	if !g.Truthy() {
		t.Skip("no WebGPU in this browser")
	}
	a, err := await(g.Call("requestAdapter"))
	if err != nil || !a.Truthy() {
		t.Skipf("no adapter: %v", err)
	}
	dev, err := await(a.Call("requestDevice"))
	if err != nil {
		t.Fatal(err)
	}
	q := dev.Get("queue")
	q.Call("submit", []any{dev.Call("createCommandEncoder").Call("finish")})
	if _, err := await(q.Call("onSubmittedWorkDone")); err != nil {
		t.Fatal(err)
	}
	if lostNow(dev) {
		t.Fatal("healthy device reported lost")
	}
	dev.Call("destroy")
	await(q.Call("onSubmittedWorkDone")) // the wait Synchronize does
	if !lostNow(dev) {
		t.Fatal("destroyed device not reported lost after the wait")
	}
	if lost.Load() {
		t.Fatal("a throwaway device's loss reached the global flag")
	}
}
