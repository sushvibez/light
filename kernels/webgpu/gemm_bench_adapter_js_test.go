//go:build js && !nowebgpu

package webgpu_test

import (
	"syscall/js"
	"testing"
)

// logAdapter logs what the browser reports about the high-performance
// adapter (the one internal/gpu requests), the fallback (software) flag and
// the browser version, so a timing can be tied to real hardware.
func logAdapter(t *testing.T) {
	t.Helper()
	nav := js.Global().Get("navigator")
	a, ok := awaitJS(nav.Get("gpu").Call("requestAdapter", map[string]any{"powerPreference": "high-performance"}))
	if !ok || !a.Truthy() {
		t.Log("browser adapter: none")
		return
	}
	info := a.Get("info")
	t.Logf("browser adapter: vendor %q architecture %q device %q description %q",
		info.Get("vendor").String(), info.Get("architecture").String(), info.Get("device").String(), info.Get("description").String())
	t.Logf("isFallbackAdapter: info %v, adapter %v", info.Get("isFallbackAdapter"), a.Get("isFallbackAdapter"))
	t.Logf("shader-f16 %v, subgroups %v", a.Get("features").Call("has", "shader-f16").Bool(), a.Get("features").Call("has", "subgroups").Bool())
	t.Logf("userAgent %q", nav.Get("userAgent").String())
	if uad := nav.Get("userAgentData"); uad.Truthy() {
		if v, ok := awaitJS(uad.Call("getHighEntropyValues", []any{"fullVersionList", "platformVersion"})); ok {
			for i, l := 0, v.Get("fullVersionList"); i < l.Length(); i++ {
				t.Logf("brand %q %s", l.Index(i).Get("brand").String(), l.Index(i).Get("version").String())
			}
			t.Logf("platform %s %s", v.Get("platform").String(), v.Get("platformVersion").String())
		}
	}
}

func awaitJS(p js.Value) (js.Value, bool) {
	type res struct {
		v  js.Value
		ok bool
	}
	ch := make(chan res, 1)
	then := js.FuncOf(func(_ js.Value, a []js.Value) any { ch <- res{a[0], true}; return nil })
	catch := js.FuncOf(func(_ js.Value, a []js.Value) any { ch <- res{a[0], false}; return nil })
	defer then.Release()
	defer catch.Release()
	p.Call("then", then).Call("catch", catch)
	r := <-ch
	return r.v, r.ok
}
