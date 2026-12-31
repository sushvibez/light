package registry_test

import (
	"errors"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/registry"
)

func TestRegisterAndLookup(t *testing.T) {
	key := registry.Key{Op: "_test_add", Dev: device.KindCPU, DType: dtype.F32}
	called := false
	registry.Register(key, func(ctx *registry.Context) error {
		called = true
		return nil
	})
	fn, err := registry.Lookup(key)
	if err != nil {
		t.Fatal(err)
	}
	if err := fn(nil); err != nil {
		t.Errorf("kernel returned error: %v", err)
	}
	if !called {
		t.Error("kernel not invoked")
	}
}

func TestLookupNotFound(t *testing.T) {
	_, err := registry.Lookup(registry.Key{Op: "_nonexistent", Dev: device.KindCPU, DType: dtype.F32})
	if !errors.Is(err, registry.ErrKernelNotFound) {
		t.Errorf("expected ErrKernelNotFound, got %v", err)
	}
}

func TestRegisterDuplicate(t *testing.T) {
	key := registry.Key{Op: "_test_dup", Dev: device.KindCPU, DType: dtype.F32}
	registry.Register(key, func(ctx *registry.Context) error { return nil })
	defer func() {
		if r := recover(); r == nil {
			t.Error("expected panic on duplicate register")
		}
	}()
	registry.Register(key, func(ctx *registry.Context) error { return nil })
}

func TestKeyString(t *testing.T) {
	k := registry.Key{Op: "add", Dev: device.KindCPU, DType: dtype.F32}
	s := k.String()
	if s == "" {
		t.Error("empty string")
	}
}

func TestRegistered(t *testing.T) {
	// At least our own test registrations should be present.
	keys := registry.Registered()
	found := false
	for _, k := range keys {
		if k.Op == "_test_add" {
			found = true
			break
		}
	}
	if !found {
		t.Error("Registered() should include _test_add")
	}
}

// A device kind's fallback supplies kernels it has none for; registered
// kernels win, and keys the fallback declines stay not-found.
func TestFallback(t *testing.T) {
	kind := device.Kind(200) // no real backend uses it
	registry.Register(registry.Key{Op: "_test_fb_own", Dev: kind, DType: dtype.F32}, func(*registry.Context) error { return nil })
	var asked []string
	registry.SetFallback(kind, func(k registry.Key) (registry.Kernel, bool) {
		asked = append(asked, k.Op)
		if k.Op != "_test_fb_yes" {
			return nil, false
		}
		return func(*registry.Context) error { return errors.New("from fallback") }, true
	})
	defer registry.SetFallback(kind, nil)
	if _, err := registry.Lookup(registry.Key{Op: "_test_fb_own", Dev: kind, DType: dtype.F32}); err != nil {
		t.Fatal(err)
	}
	fn, err := registry.Lookup(registry.Key{Op: "_test_fb_yes", Dev: kind, DType: dtype.F32})
	if err != nil {
		t.Fatal(err)
	}
	if err := fn(nil); err == nil || err.Error() != "from fallback" {
		t.Errorf("fallback kernel returned %v", err)
	}
	if _, err := registry.Lookup(registry.Key{Op: "_test_fb_no", Dev: kind, DType: dtype.F32}); !errors.Is(err, registry.ErrKernelNotFound) {
		t.Errorf("declined key: got %v, want ErrKernelNotFound", err)
	}
	if len(asked) != 2 {
		t.Errorf("fallback asked for %v, want the two unregistered keys only", asked)
	}
}
