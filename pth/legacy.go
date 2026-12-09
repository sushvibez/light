package pth

import (
	"bufio"
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// Legacy (pre-1.6, non-zip) torch.save files are a run of pickles: the
// magic number, the protocol version, a sys_info dict, the object itself
// (tensors refer to storages by persistent id ('storage', type, key,
// location, numel, view_metadata)), then the list of storage keys, then
// each storage in that order as an int64 element count followed by its raw
// little-endian bytes. Many of torchvision's older ImageNet weights
// (AlexNet, VGG, DenseNet, SqueezeNet, GoogLeNet, Inception v3 ...) are in
// this format.

// countReader counts the bytes read through it.
type countReader struct {
	r io.Reader
	n int64
}

func (c *countReader) Read(p []byte) (int, error) {
	n, err := c.r.Read(p)
	c.n += int64(n)
	return n, err
}

func openLegacy(f *os.File, key string) (*File, error) {
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	cr := &countReader{r: f}
	br := bufio.NewReader(cr)
	// unpickle reuses br (bufio.NewReader returns a large enough
	// *bufio.Reader as is), so the pickles are read back to back.
	magic, err := unpickle(br)
	if err != nil {
		return nil, fmt.Errorf("legacy magic number: %w", err)
	}
	if _, ok := magic.(int64); !ok {
		return nil, fmt.Errorf("legacy magic number is %T", magic)
	}
	proto, err := unpickle(br)
	if err != nil {
		return nil, fmt.Errorf("legacy protocol version: %w", err)
	}
	if v, ok := proto.(int64); !ok || v != 1001 {
		return nil, fmt.Errorf("legacy protocol version %v, want 1001", proto)
	}
	if _, err := unpickle(br); err != nil { // sys_info
		return nil, fmt.Errorf("legacy sys_info: %w", err)
	}
	obj, err := unpickle(br)
	if err != nil {
		return nil, fmt.Errorf("legacy object: %w", err)
	}
	keysObj, err := unpickle(br)
	if err != nil {
		return nil, fmt.Errorf("legacy storage keys: %w", err)
	}
	pf := &File{ra: f, close: f, infos: make(map[string]TensorInfo), legacy: map[string]int64{}}
	if key != "" {
		d, ok := obj.(*dict)
		if !ok {
			return nil, fmt.Errorf("top-level object is %T, cannot index key %q", obj, key)
		}
		v, ok := d.get(key)
		if !ok {
			return nil, fmt.Errorf("key %q not found (have %v)", key, d.stringKeys())
		}
		obj = v
	}
	if err := pf.collect(obj, "", ""); err != nil {
		return nil, err
	}
	esz := map[string]int{}
	for _, in := range pf.infos {
		esz[in.storage] = in.DType.Size()
	}
	kl, ok := keysObj.(*list)
	if !ok {
		return nil, fmt.Errorf("legacy storage keys are %T", keysObj)
	}
	pos := cr.n - int64(br.Buffered())
	var hdr [8]byte
	for _, k := range kl.items {
		ks, ok := k.(string)
		if !ok {
			return nil, fmt.Errorf("legacy storage key is %T", k)
		}
		if _, err := f.ReadAt(hdr[:], pos); err != nil {
			return nil, fmt.Errorf("legacy storage %s: %w", ks, err)
		}
		n := int64(binary.LittleEndian.Uint64(hdr[:]))
		pos += 8
		pf.legacy[ks] = pos
		s, ok := esz[ks]
		if !ok {
			// A storage no tensor uses: its element size is unknown, so
			// nothing after it can be located.
			break
		}
		pos += n * int64(s)
	}
	return pf, nil
}

// legacyBytes reads the part of a legacy storage a view touches; the view
// offset is applied by the caller's gather (offset 0 here, as the bytes
// start at the view's first element).
func (pf *File) legacyBytes(info TensorInfo, esz int) ([]byte, error) {
	start, ok := pf.legacy[info.storage]
	if !ok {
		return nil, fmt.Errorf("legacy storage %q not located", info.storage)
	}
	last, empty := info.Offset, false
	for i, d := range info.Shape {
		if d == 0 {
			empty = true
			break
		}
		last += (d - 1) * info.Strides[i]
	}
	if empty {
		return nil, nil
	}
	if last+1 > info.storageSize {
		return nil, fmt.Errorf("view [%d, %d] outside the %d-element storage", info.Offset, last, info.storageSize)
	}
	buf := make([]byte, (last+1-info.Offset)*esz)
	if _, err := pf.ra.ReadAt(buf, start+int64(info.Offset*esz)); err != nil {
		return nil, err
	}
	return buf, nil
}
