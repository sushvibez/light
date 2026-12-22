package pth

import (
	"io"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/ops"
	"github.com/sushvibez/light/tensor"
)

// Fixtures from scripts/verify/gen_npy_pth_fixtures.py (torch 2.11):
// w = arange(12, f32).reshape(3,4) * 0.25.
func wantW() []float32 {
	w := make([]float32, 12)
	for i := range w {
		w[i] = float32(i) * 0.25
	}
	return w
}

func f32s(t *testing.T, x *tensor.Tensor) []float32 {
	t.Helper()
	var err error
	if x.DType() != dtype.F32 {
		if x, err = ops.Cast(x, dtype.F32); err != nil {
			t.Fatal(err)
		}
	}
	if x.Device().Kind() != device.KindCPU {
		if x, err = x.To(device.CPU()); err != nil {
			t.Fatal(err)
		}
	}
	return tensor.MustSlice[float32](x)
}

func expect(t *testing.T, name string, x *tensor.Tensor, dt dtype.DType, dims []int, want []float32) {
	t.Helper()
	if x == nil {
		t.Fatalf("%s: missing", name)
	}
	if x.DType() != dt {
		t.Fatalf("%s: dtype %v want %v", name, x.DType(), dt)
	}
	d := x.Shape().Dims()
	if len(d) != len(dims) {
		t.Fatalf("%s: shape %v want %v", name, d, dims)
	}
	for i := range d {
		if d[i] != dims[i] {
			t.Fatalf("%s: shape %v want %v", name, d, dims)
		}
	}
	got := f32s(t, x)
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s[%d] = %v want %v (all %v)", name, i, got[i], want[i], got)
		}
	}
}

func checkStateDict(t *testing.T, m map[string]*tensor.Tensor) {
	t.Helper()
	if len(m) != 14 {
		t.Fatalf("got %d tensors: %v", len(m), keys(m))
	}
	w := wantW()
	expect(t, "lin.weight", m["lin.weight"], dtype.F32, []int{3, 4}, w)
	expect(t, "lin.bias", m["lin.bias"], dtype.F32, []int{3}, []float32{1, -2, 3})
	// w.t(): strides (1,4) over the same storage → gathered row-major.
	expect(t, "w_t", m["w_t"], dtype.F32, []int{4, 3}, []float32{0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75})
	// w[1:, 1:3]: offset 5, strides (4,1).
	expect(t, "w_slice", m["w_slice"], dtype.F32, []int{2, 2}, []float32{1.25, 1.5, 2.25, 2.5})
	expect(t, "bf16", m["bf16"], dtype.BF16, []int{3, 4}, w)
	expect(t, "f16", m["f16"], dtype.F16, []int{3, 4}, w)
	expect(t, "f64", m["f64"], dtype.F64, []int{3, 4}, w)
	expect(t, "i64", m["i64"], dtype.I64, []int{2, 2}, []float32{-5, 6, 7, 8})
	expect(t, "i32", m["i32"], dtype.I32, []int{2}, []float32{9, -10})
	expect(t, "i16", m["i16"], dtype.I16, []int{2}, []float32{11, -12})
	expect(t, "i8", m["i8"], dtype.I8, []int{2}, []float32{13, -14})
	expect(t, "u8", m["u8"], dtype.U8, []int{2}, []float32{255, 16})
	expect(t, "bool", m["bool"], dtype.U8, []int{2}, []float32{1, 0})
	expect(t, "scalar", m["scalar"], dtype.F32, []int{}, []float32{2.5})
}

func keys(m map[string]*tensor.Tensor) []string {
	var ks []string
	for k := range m {
		ks = append(ks, k)
	}
	return ks
}

func TestStateDictProtocols(t *testing.T) {
	for _, f := range []string{"testdata/state_dict.pth", "testdata/state_dict_p4.pth"} {
		m, err := Load(f, "", device.CPU())
		if err != nil {
			t.Fatalf("%s: %v", f, err)
		}
		checkStateDict(t, m)
	}
}

// Legacy (pre-1.6, non-zip) torch.save files, the format of many of
// torchvision's older ImageNet weights: shared storages, views and every
// dtype, plus a key into a checkpoint dict.
func TestLegacyFormat(t *testing.T) {
	m, err := Load("testdata/state_dict_legacy.pth", "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	checkStateDict(t, m)
	m, err = Load("testdata/checkpoint_legacy.pth", "state_dict", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	checkStateDict(t, m)
}

// torch 0.3 / 0.4 legacy saves (pytorch/examples' fast_neural_style
// saved_models): tensors rebuilt by _rebuild_tensor (four arguments) and an
// OrderedDict with a _metadata attribute
// (scripts/verify/gen_pth_torch04_fixture.py). These loaded as an empty
// state dict before.
func TestLegacyRebuildTensor(t *testing.T) {
	m, err := Load("testdata/state_dict_torch04.pth", "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m) != 6 {
		t.Fatalf("got %d tensors: %v", len(m), keys(m))
	}
	w := wantW()
	expect(t, "conv1.conv2d.weight", m["conv1.conv2d.weight"], dtype.F32, []int{3, 4}, w)
	expect(t, "conv1.conv2d.bias", m["conv1.conv2d.bias"], dtype.F32, []int{3}, []float32{1, -2, 3})
	expect(t, "in1.weight", m["in1.weight"], dtype.F32, []int{4, 3}, []float32{0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75})
	expect(t, "in1.running_mean", m["in1.running_mean"], dtype.F32, []int{2, 2}, []float32{1.25, 1.5, 2.25, 2.5})
	expect(t, "in1.running_var", m["in1.running_var"], dtype.F64, []int{2}, []float32{0.5, 4})
	expect(t, "steps", m["steps"], dtype.I64, []int{2}, []float32{-5, 6})
}

func TestCheckpointKeyAndLazy(t *testing.T) {
	// Without a key the non-tensor entries (epoch, lr) are skipped and the
	// nested state dict is flattened with its prefix.
	m, err := Load("testdata/checkpoint.pth", "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m) != 14 || m["state_dict.lin.weight"] == nil {
		t.Fatalf("flattened: %v", keys(m))
	}
	f, err := Open("testdata/checkpoint.pth", "state_dict")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if len(f.Names()) != 14 {
		t.Fatalf("names %v", f.Names())
	}
	info := f.Infos()["w_t"]
	if info.Offset != 0 || info.Strides[0] != 1 || info.Strides[1] != 4 || info.storageSize != 12 {
		t.Fatalf("w_t info %+v", info)
	}
	x, err := f.Get("w_slice", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	expect(t, "w_slice", x, dtype.F32, []int{2, 2}, []float32{1.25, 1.5, 2.25, 2.5})
	if _, err := Open("testdata/checkpoint.pth", "nope"); err == nil {
		t.Fatal("missing key should error")
	}
}

func TestPickledModule(t *testing.T) {
	m, err := Load("testdata/module.pth", "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m) != 2 {
		t.Fatalf("got %v", keys(m))
	}
	expect(t, "weight", m["weight"], dtype.F32, []int{3, 4}, wantW())
	expect(t, "bias", m["bias"], dtype.F32, []int{3}, []float32{1, -2, 3})
}

func TestLoadCUDA(t *testing.T) {
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	m, err := Load("testdata/state_dict.pth", "", dev)
	if err != nil {
		t.Fatal(err)
	}
	checkStateDict(t, m)
}

func TestBareTensor(t *testing.T) {
	m, err := Load("testdata/tensor.pth", "", device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	if len(m) != 1 {
		t.Fatalf("got %v", keys(m))
	}
	expect(t, `""`, m[""], dtype.F32, []int{4, 3}, []float32{0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75})
}

type countingReaderAt struct {
	r io.ReaderAt
	n int64
}

func (c *countingReaderAt) ReadAt(p []byte, off int64) (int, error) {
	n, err := c.r.ReadAt(p, off)
	c.n += int64(n)
	return n, err
}

// A view reads only the bytes it spans of its (stored) storage member, not
// the whole storage: AniGen's 3.4 GB denoiser.pt keeps its parameters as
// views of one storage and was read once per tensor (130 GB and counting).
func TestViewReadsItsRangeOnly(t *testing.T) {
	f, err := Open("testdata/state_dict.pth", "")
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	c := &countingReaderAt{r: f.ra}
	f.ra = c
	x, err := f.Get("w_slice", device.CPU()) // w[1:, 1:3] of a 12-float storage: elements 5..10
	if err != nil {
		t.Fatal(err)
	}
	expect(t, "w_slice", x, dtype.F32, []int{2, 2}, []float32{1.25, 1.5, 2.25, 2.5})
	if c.n != 6*4 {
		t.Errorf("read %d bytes for w_slice, want 24 (elements 5..10)", c.n)
	}
	if x, err = f.Get("w_t", device.CPU()); err != nil {
		t.Fatal(err)
	}
	expect(t, "w_t", x, dtype.F32, []int{4, 3}, []float32{0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75})
}
