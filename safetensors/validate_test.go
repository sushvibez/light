package safetensors_test

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/testtmp"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// A contiguous prefix view keeps its parent's larger backing storage; Write
// must serialise only the logical bytes or every later tensor shifts (R1).
func TestWritePrefixViewKeepsLaterOffsets(t *testing.T) {
	parent, _ := tensor.New([]float32{1, 2, 3, 4}, []int{4}, device.CPU())
	a, err := parent.Narrow(0, 0, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, _ := tensor.New([]float32{9}, []int{1}, device.CPU())
	r := buildFile(t, map[string]*tensor.Tensor{"a": a, "b": b}, nil)
	loaded, _, err := safetensors.Load(r, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if got := tensor.MustSlice[float32](loaded["a"]); !slices.Equal(got, []float32{1, 2}) {
		t.Errorf("a = %v, want [1 2]", got)
	}
	if got := tensor.MustSlice[float32](loaded["b"]); !slices.Equal(got, []float32{9}) {
		t.Errorf("b = %v, want [9]", got)
	}
}

func TestWriteRejectsReservedName(t *testing.T) {
	x, _ := tensor.New([]float32{1}, []int{1}, device.CPU())
	var buf bytes.Buffer
	if err := safetensors.Write(&buf, map[string]*tensor.Tensor{"__metadata__": x}, nil); err == nil {
		t.Fatal("Write accepted the reserved __metadata__ name")
	}
}

// rawFile assembles a safetensors byte stream from a literal header and data.
func rawFile(header string, data []byte) []byte {
	out := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	out = append(out, header...)
	return append(out, data...)
}

// readerAtOnly hides Size so the reader paths cannot learn the input length.
type readerAtOnly struct{ r io.ReaderAt }

func (o readerAtOnly) ReadAt(p []byte, off int64) (int, error) { return o.r.ReadAt(p, off) }

// Malformed headers must produce errors, never panics or huge allocations,
// through every reader variant: Load (sized and unsized input), LoadTensor,
// and the memory-mapped LoadFiles path (R13).
func TestMalformedHeadersError(t *testing.T) {
	cases := map[string]string{
		"reversed range":     `{"x":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}`,
		"negative offsets":   `{"x":{"dtype":"F32","shape":[1],"data_offsets":[-12,-8]}}`,
		"very negative":      `{"x":{"dtype":"F32","shape":[1],"data_offsets":[-9000000000000000000,-8999999999999999996]}}`,
		"negative dim":       `{"x":{"dtype":"F32","shape":[-1],"data_offsets":[0,0]}}`,
		"negative dim pair":  `{"x":{"dtype":"F32","shape":[-1,-4],"data_offsets":[0,16]}}`,
		"shape overflow":     `{"x":{"dtype":"F32","shape":[4611686018427387904,4],"data_offsets":[0,0]}}`,
		"byte size overflow": `{"x":{"dtype":"F64","shape":[2305843009213693952],"data_offsets":[0,0]}}`,
		"past data end":      `{"x":{"dtype":"F32","shape":[1000000000],"data_offsets":[0,4000000000]}}`,
		"bad dtype":          `{"x":{"dtype":"Q9","shape":[1],"data_offsets":[0,4]}}`,
		"size mismatch":      `{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}`,
	}
	dir := testtmp.Dir(t)
	i := 0
	for name, header := range cases {
		file := rawFile(header, []byte{1, 2, 3, 4})
		if _, _, err := safetensors.Load(bytes.NewReader(file), device.CPU()); err == nil {
			t.Errorf("%s: Load accepted it", name)
		}
		if _, err := safetensors.LoadTensor(bytes.NewReader(file), "x", device.CPU()); err == nil {
			t.Errorf("%s: LoadTensor accepted it", name)
		}
		if name != "past data end" { // unsized: only the short read rejects it
			if _, _, err := safetensors.Load(readerAtOnly{bytes.NewReader(file)}, device.CPU()); err == nil {
				t.Errorf("%s: unsized Load accepted it", name)
			}
		}
		path := filepath.Join(dir, fmt.Sprintf("m%d.safetensors", i))
		i++
		if err := os.WriteFile(path, file, 0o644); err != nil {
			t.Fatal(err)
		}
		if _, _, err := safetensors.LoadFiles([]string{path}, device.CPU()); err == nil {
			t.Errorf("%s: LoadFiles (mmap) accepted it", name)
		}
	}
}

func TestHugeHeaderLengthRejected(t *testing.T) {
	for _, n := range []uint64{1 << 31, 1 << 40, 1<<63 + 5, ^uint64(0)} {
		file := binary.LittleEndian.AppendUint64(nil, n)
		file = append(file, "{}"...)
		if _, _, err := safetensors.Header(bytes.NewReader(file)); err == nil {
			t.Errorf("header length %d accepted for a 10-byte input", n)
		}
		// Unknown size: still bounded before allocating.
		if _, _, err := safetensors.Header(readerAtOnly{bytes.NewReader(file)}); err == nil {
			t.Errorf("header length %d accepted for an unsized input", n)
		}
	}
}

// Valid files still round-trip through the mapped path, including an
// empty tensor next to a non-empty one.
func TestMappedRoundTrip(t *testing.T) {
	a, _ := tensor.New([]float32{1, 2, 3}, []int{3}, device.CPU())
	e, _ := tensor.Zeros(dtype.F32, []int{0, 2}, device.CPU())
	var buf bytes.Buffer
	if err := safetensors.Write(&buf, map[string]*tensor.Tensor{"a": a, "e": e}, nil); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(testtmp.Dir(t), "ok.safetensors")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	// The tensors map the file, which Windows cannot delete while mapped:
	// before TempDir's cleanup, drop them and let the collector unmap it.
	t.Cleanup(func() { waitRemovable(t, path) })
	got, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if v := tensor.MustSlice[float32](got["a"]); !slices.Equal(v, []float32{1, 2, 3}) {
		t.Errorf("a = %v", v)
	}
	if got["e"].NumElements() != 0 {
		t.Errorf("e has %d elements", got["e"].NumElements())
	}
}

// waitRemovable collects garbage until path can be removed (its mapping's
// cleanup has run), for up to five seconds.
func waitRemovable(t *testing.T, path string) {
	t.Helper()
	var err error
	for range 100 {
		runtime.GC()
		if err = os.Remove(path); err == nil || os.IsNotExist(err) {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
	t.Logf("%s still mapped: %v", path, err)
}

// mlx writes an unpadded header, leaving tensor data at offsets that are
// not a multiple of the element size. Such tensors stay mapped: a
// contiguous slice copies only its own bytes, and the first full read
// copies the whole tensor to an aligned buffer.
func TestMappedMisaligned(t *testing.T) {
	vals := make([]byte, 48)
	for i := range 12 {
		binary.LittleEndian.PutUint32(vals[4*i:], uint32(i))
	}
	hdr := []byte(`{"w":{"dtype":"U32","shape":[4,3],"data_offsets":[0,48]}}`)
	if (8+len(hdr))%2 == 0 {
		hdr = append(hdr, ' ')
	}
	var buf bytes.Buffer
	binary.Write(&buf, binary.LittleEndian, uint64(len(hdr)))
	buf.Write(hdr)
	buf.Write(vals)
	path := filepath.Join(testtmp.Dir(t), "odd.safetensors")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { waitRemovable(t, path) })
	got, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	w := got["w"]
	row, err := w.Narrow(0, 2, 1)
	if err == nil {
		row, err = row.Contiguous()
	}
	if err != nil {
		t.Fatal(err)
	}
	if v := tensor.MustSlice[uint32](row); !slices.Equal(v, []uint32{6, 7, 8}) {
		t.Errorf("row 2 = %v", v)
	}
	if !w.Storage().Unaligned() {
		t.Error("slicing aligned the whole tensor")
	}
	all := tensor.MustSlice[uint32](w)
	for i, v := range all {
		if v != uint32(i) {
			t.Fatalf("w = %v", all)
		}
	}
	if w.Storage().Unaligned() {
		t.Error("still unaligned after a full read")
	}
}

// Write pads the header to 8 bytes and orders tensors by element size, so
// each tensor starts aligned for its dtype and maps in place, whatever the
// mix of dtypes and odd lengths.
func TestWriteAlignsForMapping(t *testing.T) {
	cpu := device.CPU()
	mk := func(dt dtype.DType, n int) *tensor.Tensor {
		x, err := tensor.Zeros(dt, []int{n}, cpu)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	ts := map[string]*tensor.Tensor{"a_u8": mk(dtype.U8, 3), "b_f16": mk(dtype.F16, 5), "c_f32": mk(dtype.F32, 7), "d_i64": mk(dtype.I64, 1), "e_bf16": mk(dtype.BF16, 1)}
	var buf bytes.Buffer
	if err := safetensors.Write(&buf, ts, map[string]string{"k": "v"}); err != nil {
		t.Fatal(err)
	}
	hlen := binary.LittleEndian.Uint64(buf.Bytes()[:8])
	if hlen%8 != 0 {
		t.Fatalf("header length %d not a multiple of 8", hlen)
	}
	path := filepath.Join(testtmp.Dir(t), "aligned.safetensors")
	if err := os.WriteFile(path, buf.Bytes(), 0o644); err != nil {
		t.Fatal(err)
	}
	got, meta, err := safetensors.LoadFiles([]string{path}, cpu)
	if err != nil {
		t.Fatal(err)
	}
	if meta["k"] != "v" || len(got) != len(ts) {
		t.Fatalf("metadata %v, %d tensors", meta, len(got))
	}
	for n, x := range got {
		if x.Storage().Unaligned() {
			t.Errorf("%s: misaligned", n)
		}
		if x.DType() != ts[n].DType() || !x.Shape().Equal(ts[n].Shape()) {
			t.Errorf("%s: %v %v", n, x.DType(), x.Shape())
		}
	}
}

// A complex64 tensor (torch's rope_phases buffers) loads as its real view:
// F32 with a trailing axis of 2, real and imaginary parts interleaved.
func TestLoadComplex64AsRealView(t *testing.T) {
	var data []byte
	for _, v := range []float32{1, 2, 3, 4, 5, 6} {
		data = binary.LittleEndian.AppendUint32(data, math.Float32bits(v))
	}
	raw := rawFile(`{"p":{"dtype":"C64","shape":[3],"data_offsets":[0,24]}}`, data)
	got, _, err := safetensors.Load(bytes.NewReader(raw), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	p := got["p"]
	if p.DType() != dtype.F32 || !slices.Equal(p.Shape().Dims(), []int{3, 2}) {
		t.Fatalf("p is %v %v, want F32 [3 2]", p.DType(), p.Shape())
	}
	if v := tensor.MustSlice[float32](p); !slices.Equal(v, []float32{1, 2, 3, 4, 5, 6}) {
		t.Errorf("p = %v", v)
	}
}
