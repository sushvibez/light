//go:build js

package gpu

import (
	"syscall/js"
	"testing"
)

// throwawayDevice requests a browser device that is not the one Light uses.
func throwawayDevice(t *testing.T) js.Value {
	t.Helper()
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
	return dev
}

// sleepJS yields to the browser's event loop for ms milliseconds.
func sleepJS(ms int) {
	f := js.FuncOf(func(_ js.Value, a []js.Value) any {
		js.Global().Call("setTimeout", a[0], ms)
		return nil
	})
	defer f.Release()
	await(js.Global().Get("Promise").New(f))
}

// TestWatchNoGoCallbacks checks that a device's uncaptured errors and its
// loss are collected by watch (JS arrays, no Go callback attached) and
// counted when Go asks, on throwaway devices whose events never reach the
// global state. The last device is left with an error and a loss still
// pending when the test returns: with Go callbacks attached they arrived
// after the program had exited and the browser logged "Go program has
// already exited" (a manual check of the test output, which the exit code
// cannot show).
func TestWatchNoGoCallbacks(t *testing.T) {
	dev := throwawayDevice(t)
	w := watch(dev)
	if w.errors() != 0 || w.isLost() {
		t.Fatal("fresh device reports an error or a loss")
	}
	dev.Call("createBuffer", map[string]any{"size": 16, "usage": 0}) // invalid usage
	for i := 0; i < 50 && w.errs.Length() == 0; i++ {
		await(dev.Get("queue").Call("onSubmittedWorkDone")) // flushes the error to the page
		sleepJS(10)
	}
	if n := w.errors(); n != 1 {
		t.Fatalf("uncaptured errors: %d, want 1", n)
	}
	dev.Call("destroy")
	for i := 0; i < 50 && !w.isLost(); i++ {
		sleepJS(10)
	}
	if !w.isLost() {
		t.Fatal("destroyed device not reported lost")
	}
	if watched != nil && (watched.isLost() || lost.Load()) {
		t.Fatal("a throwaway device's loss reached the global state")
	}

	pending := throwawayDevice(t)
	watch(pending)
	pending.Call("createBuffer", map[string]any{"size": 16, "usage": 0})
	pending.Call("destroy")
}
