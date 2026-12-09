package pth

import (
	"fmt"
	"strings"
)

// Value reads a plain (non-tensor) entry of a checkpoint's top-level dict,
// such as a config dict saved next to the state dict: dicts become
// map[string]any (string keys only), lists and tuples []any, and ints,
// floats, strings, bools and None stay int64, float64, string, bool and
// nil. Tensors and other objects come back as nil. ok is false when the key
// is missing.
func Value(path, key string) (v any, ok bool, err error) {
	pf, err := Open(path, "")
	if err != nil {
		return nil, false, err
	}
	defer pf.Close()
	for _, zf := range pf.zr.File {
		if !strings.HasSuffix(zf.Name, "data.pkl") {
			continue
		}
		rc, err := zf.Open()
		if err != nil {
			return nil, false, err
		}
		obj, err := unpickle(rc)
		rc.Close()
		if err != nil {
			return nil, false, fmt.Errorf("pth: %s: %w", zf.Name, err)
		}
		d, isDict := obj.(*dict)
		if !isDict {
			return nil, false, fmt.Errorf("pth: top-level object is %T, cannot index key %q", obj, key)
		}
		raw, found := d.get(key)
		if !found {
			return nil, false, nil
		}
		return plain(raw), true, nil
	}
	return nil, false, fmt.Errorf("pth: %s has no data.pkl member", path)
}

func plain(o any) any {
	switch x := o.(type) {
	case *dict:
		m := make(map[string]any, len(x.keys))
		for i, k := range x.keys {
			if s, ok := k.(string); ok {
				m[s] = plain(x.vals[i])
			}
		}
		return m
	case *list:
		return plainItems(x.items)
	case *tuple:
		return plainItems(x.items)
	case int64, float64, string, bool:
		return x
	}
	return nil
}

func plainItems(items []any) []any {
	out := make([]any, len(items))
	for i, it := range items {
		out[i] = plain(it)
	}
	return out
}
