package quant_test

import (
	"encoding/binary"
	"math"
	"os"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/quant"
	"github.com/sushvibez/light/tensor"
)

// Dequantize equals gguf-py's dequantize (llama.cpp's NumPy port of ggml)
// bit for bit on random blocks with odd scale fields
// (scripts/verify/make_gguf_dequant_fixtures.py).
func TestDequantizeMatchesGGUFPy(t *testing.T) {
	for _, dt := range []dtype.DType{dtype.Q4_0, dtype.Q4_1, dtype.Q5_0, dtype.Q5_1, dtype.Q8_0,
		dtype.Q2_K, dtype.Q3_K, dtype.Q4_K, dtype.Q5_K, dtype.Q6_K} {
		raw, err := os.ReadFile("testdata/ggufref/" + dt.String() + ".bin")
		if err != nil {
			t.Fatal(err)
		}
		ref, err := os.ReadFile("testdata/ggufref/" + dt.String() + ".f32")
		if err != nil {
			t.Fatal(err)
		}
		n := len(ref) / 4
		src, err := tensor.FromBytes(raw, dt, []int{n}, device.CPU())
		if err != nil {
			t.Fatal(dt, err)
		}
		out, err := quant.Dequantize(src)
		if err != nil {
			t.Fatal(dt, err)
		}
		got := tensor.MustSlice[float32](out)
		for i := range n {
			want := binary.LittleEndian.Uint32(ref[4*i:])
			if math.Float32bits(got[i]) != want {
				t.Fatalf("%v [%d] = %g, gguf-py %g", dt, i, got[i], math.Float32frombits(want))
			}
		}
	}
}
