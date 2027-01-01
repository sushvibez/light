//go:build !nocuda && cgo

package cuda

import (
	"archive/zip"
	"bytes"
	_ "embed"
	"errors"
	"fmt"
	"io"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/internal/cudart"
)

//go:embed ptx/elementwise.ptx
var elementwisePTX []byte

//go:embed ptx/dequant.ptx
var dequantPTX []byte

//go:embed ptx/cnn_backward.ptx
var cnnBackwardPTX []byte

//go:embed ptx/batchnorm.ptx
var batchnormPTX []byte

//go:embed ptx/bf16_ops.ptx
var bf16OpsPTX []byte

//go:embed ptx/groupnorm.ptx
var groupnormPTX []byte

//go:embed ptx/rope_scaled.ptx
var ropeScaledPTX []byte

//go:embed ptx/shape_ops.ptx
var shapeOpsPTX []byte

//go:embed ptx/conv3d.ptx
var conv3dPTX []byte

//go:embed ptx/gated.ptx
var gatedPTX []byte

//go:embed ptx/flash_attn_bf16.ptx
var flashAttnBF16PTX []byte

//go:embed ptx/flash_attn.ptx
var flashAttnPTX []byte

//go:embed ptx/matmul_int8.ptx
var matmulInt8PTX []byte

//go:embed ptx/matmul_q.ptx
var matmulQPTX []byte

//go:embed ptx/sort.ptx
var sortPTX []byte

//go:embed ptx/conv_transpose.ptx
var convTransposePTX []byte

//go:embed ptx/index_ops.ptx
var indexOpsPTX []byte

//go:embed ptx/moe.ptx
var moePTX []byte

//go:embed ptx/moe_gguf.ptx
var moeGGUFPTX []byte

//go:embed ptx/gated_delta.ptx
var gatedDeltaPTX []byte

//go:embed ptx/fp8_block.ptx
var fp8BlockPTX []byte

//go:embed ptx/int4.ptx
var int4PTX []byte

//go:embed ptx/kv_ring.ptx
var kvRingPTX []byte

//go:embed ptx/decode_attn.ptx
var decodeAttnPTX []byte

//go:embed ptx/gemv.ptx
var gemvPTX []byte

//go:embed ptx/idol.ptx
var idolPTX []byte

//go:embed ptx/adamw.ptx
var adamwPTX []byte

type lazyModule struct {
	name string
	data []byte
	mu   sync.Mutex
	mod  *cudart.Module
}

// load JITs the module on first use. A failed load is not cached: the
// driver can reject cuModuleLoadDataEx with CUDA_ERROR_INVALID_CONTEXT on a
// thread whose context is stale, so we re-bind the primary context and
// retry once, and leave the slot empty for the next caller if that fails
// too (otherwise every later kernel lookup would report "not found").
func (lm *lazyModule) load() (*cudart.Module, error) {
	lm.mu.Lock()
	defer lm.mu.Unlock()
	if lm.mod != nil {
		return lm.mod, nil
	}
	data, err := modulePTX(lm.name, lm.data)
	if err != nil {
		return nil, err
	}
	mod, err := cudart.ModuleLoadData(data)
	if err != nil {
		if bindErr := cudart.BindPrimaryContext(); bindErr != nil {
			return nil, fmt.Errorf("module %s: %w (rebind: %v)", lm.name, err, bindErr)
		}
		if mod, err = cudart.ModuleLoadData(data); err != nil {
			if errors.Is(err, cudart.ErrPTXTooNew) {
				v, _ := cudart.DriverVersion()
				return nil, fmt.Errorf("module %s: %w; %s", lm.name, err, ptxDriverHint(data, v))
			}
			return nil, fmt.Errorf("module %s: %w", lm.name, err)
		}
	}
	lm.mod = mod
	return mod, nil
}

// sm75Zip holds every module compiled for compute_75 (Turing: T4, RTX 20xx)
// but those listed in its sm80_only.txt, whose kernels use sm_80
// instructions (scripts/nvrtc_ptx.py --all writes it). The driver cannot JIT
// the compute_80 PTX for an older GPU, so modulePTX swaps these in there;
// compute capability 8.0 and newer load the compute_80 PTX as before.
//
//go:embed ptx/sm75.zip
var sm75Zip []byte

var (
	sm75Once  sync.Once
	sm75PTX   map[string][]byte // module name -> compute_75 PTX
	sm75Only8 map[string]string // module name -> the sm_80 instruction it needs
	sm75Err   error
	ccByDev   sync.Map // device ordinal -> int (major*10 + minor)
)

func loadSM75() {
	z, err := zip.NewReader(bytes.NewReader(sm75Zip), int64(len(sm75Zip)))
	if err != nil {
		sm75Err = fmt.Errorf("cuda: compute_75 kernels: %w", err)
		return
	}
	sm75PTX, sm75Only8 = map[string][]byte{}, map[string]string{}
	for _, f := range z.File {
		r, err := f.Open()
		if err != nil {
			sm75Err = fmt.Errorf("cuda: compute_75 kernels: %w", err)
			return
		}
		b, err := io.ReadAll(r)
		r.Close()
		if err != nil {
			sm75Err = fmt.Errorf("cuda: compute_75 kernels: %w", err)
			return
		}
		if f.Name == "sm80_only.txt" {
			for _, line := range strings.Split(strings.TrimSpace(string(b)), "\n") {
				if name, why, ok := strings.Cut(line, " "); ok {
					sm75Only8[name] = why
				}
			}
			continue
		}
		sm75PTX[strings.TrimSuffix(f.Name, ".ptx")] = b
	}
}

// currentCC is the current device's compute capability as major*10+minor.
func currentCC() (int, error) {
	ord, err := cudart.CurrentDevice()
	if err != nil {
		return 0, err
	}
	if v, ok := ccByDev.Load(ord); ok {
		return v.(int), nil
	}
	p, err := cudart.GetDeviceProperties(ord)
	if err != nil {
		return 0, err
	}
	cc := p.ComputeMajor*10 + p.ComputeMinor
	ccByDev.Store(ord, cc)
	return cc, nil
}

// modulePTX is the PTX to load for module name on the current device: the
// embedded compute_80 data on compute capability 8.0 and newer, the
// compute_75 build from sm75Zip on 7.x, an error naming the minimum GPU
// below 7.5 or for a module that needs sm_80. If the capability cannot be
// read, the compute_80 data is tried (and the driver reports any problem).
func modulePTX(name string, data []byte) ([]byte, error) {
	cc, err := currentCC()
	if err != nil {
		return data, nil
	}
	return ptxForCC(name, data, cc)
}

// ptxForCC is modulePTX for compute capability cc (major*10 + minor). PTX
// rebuilt locally for the GPU (LIGHT_PTX_ARCH=compute_75 scripts/build_ptx.sh)
// is loaded as it is.
func ptxForCC(name string, data []byte, cc int) ([]byte, error) {
	// A module built for a newer target than compute_80 (attn8_sm89: FP8
	// mma) has no build for older GPUs.
	if tgt := ptxTargetCC(data); tgt > 80 && tgt < 1<<30 && tgt > cc {
		return nil, fmt.Errorf("cuda: module %s needs a GPU of compute capability %d.%d or newer; this one is %d.%d", name, tgt/10, tgt%10, cc/10, cc%10)
	}
	if cc >= 80 || ptxTargetCC(data) <= cc {
		return data, nil
	}
	if cc < 75 {
		return nil, fmt.Errorf("cuda: module %s: Light's CUDA kernels need a GPU of compute capability 7.5 (Turing: T4, RTX 20xx) or newer; this one is %d.%d", name, cc/10, cc%10)
	}
	sm75Once.Do(loadSM75)
	if sm75Err != nil {
		return nil, sm75Err
	}
	if b, ok := sm75PTX[name]; ok {
		return b, nil
	}
	if why, ok := sm75Only8[name]; ok {
		return nil, fmt.Errorf("cuda: module %s needs a GPU of compute capability 8.0 (Ampere: A100, RTX 30xx) or newer (it uses %s); this one is %d.%d", name, why, cc/10, cc%10)
	}
	return nil, fmt.Errorf("cuda: module %s has no compute_75 build (run scripts/nvrtc_ptx.py --all); this GPU is %d.%d", name, cc/10, cc%10)
}

// ptxTargetCC is the compute capability a PTX module's .target names
// (sm_80 -> 80), or 1<<30 when it names none.
func ptxTargetCC(data []byte) int {
	m := ptxTarget.Find(data)
	if m == nil {
		return 1 << 30
	}
	cc, err := strconv.Atoi(string(m[len(".target sm_"):]))
	if err != nil {
		return 1 << 30
	}
	return cc
}

var ptxVersion = regexp.MustCompile(`(?m)^\.version (\d+)\.(\d+)`)

// ptxDriverHint says which driver a PTX module the driver refused as too
// new needs: its ISA version, the CUDA version that wrote it (ISA 9.x is
// CUDA 13.x, whose drivers are R580 and newer) and the CUDA version the
// installed driver supports (driver as cuDriverGetVersion gives it, 0 when
// unknown).
func ptxDriverHint(data []byte, driver int) string {
	have := "an older CUDA"
	if driver > 0 {
		have = fmt.Sprintf("CUDA %d.%d", driver/1000, driver%1000/10)
	}
	m := ptxVersion.FindSubmatch(data)
	if m == nil {
		return "update the NVIDIA driver (this one supports " + have + ")"
	}
	isa := string(m[1]) + "." + string(m[2])
	if string(m[1]) == "9" {
		return fmt.Sprintf("Light's kernels are PTX ISA %s (CUDA 13.%s): they need an NVIDIA driver for CUDA 13.%s or newer (R580+), this one supports %s", isa, m[2], m[2], have)
	}
	return fmt.Sprintf("Light's kernels are PTX ISA %s: update the NVIDIA driver (this one supports %s)", isa, have)
}

var modules = []*lazyModule{
	{name: "elementwise", data: elementwisePTX},
	{name: "dequant", data: dequantPTX},
	{name: "cnn_backward", data: cnnBackwardPTX},
	{name: "batchnorm", data: batchnormPTX},
	{name: "bf16_ops", data: bf16OpsPTX},
	{name: "groupnorm", data: groupnormPTX},
	{name: "rope_scaled", data: ropeScaledPTX},
	{name: "shape_ops", data: shapeOpsPTX},
	{name: "conv3d", data: conv3dPTX},
	{name: "flash_attn", data: flashAttnPTX},
	{name: "flash_attn_bf16", data: flashAttnBF16PTX},
	{name: "gated", data: gatedPTX},
	{name: "matmul_int8", data: matmulInt8PTX},
	{name: "matmul_q", data: matmulQPTX},
	{name: "sort", data: sortPTX},
	{name: "conv_transpose", data: convTransposePTX},
	{name: "index_ops", data: indexOpsPTX},
	{name: "moe", data: moePTX},
	{name: "moe_gguf", data: moeGGUFPTX},
	{name: "gated_delta", data: gatedDeltaPTX},
	{name: "fp8_block", data: fp8BlockPTX},
	{name: "int4", data: int4PTX},
	{name: "kv_ring", data: kvRingPTX},
	{name: "decode_attn", data: decodeAttnPTX},
	{name: "gemv", data: gemvPTX},
	{name: "idol", data: idolPTX},
	{name: "adamw", data: adamwPTX},
}

var (
	funcCacheMu sync.RWMutex
	funcCache   = make(map[string]*cudart.Function)
)

// GetKernel returns a cached Function for the given kernel name, searching
// each embedded PTX module in order.
func GetKernel(name string) (*cudart.Function, error) {
	funcCacheMu.RLock()
	fn, ok := funcCache[name]
	funcCacheMu.RUnlock()
	if ok {
		return fn, nil
	}
	var lastErr, loadErr, ownErr error
	entry := []byte(".entry " + name + "(")
	for _, lm := range modules {
		mod, err := lm.load()
		if err != nil {
			loadErr = err
			if ownErr == nil && bytes.Contains(lm.data, entry) {
				ownErr = err // the module that defines name (e.g. sm_80 only)
			}
			continue
		}
		fn, err := mod.GetFunction(name)
		if err != nil {
			lastErr = err
			continue
		}
		funcCacheMu.Lock()
		if existing, exists := funcCache[name]; exists {
			funcCacheMu.Unlock()
			return existing, nil
		}
		funcCache[name] = fn
		funcCacheMu.Unlock()
		return fn, nil
	}
	if ownErr != nil {
		return nil, fmt.Errorf("kernel %q: %w", name, ownErr)
	}
	if loadErr != nil {
		// A module that failed to load is the more likely explanation
		// than a genuinely missing symbol.
		return nil, fmt.Errorf("kernel %q: %w", name, loadErr)
	}
	if lastErr == nil {
		lastErr = fmt.Errorf("kernel %q not found", name)
	}
	return nil, lastErr
}

// Launch1D runs fn with a 1-D grid sized to cover n elements, 256 threads/block.
// args is a slice of pointers to each argument value.
func Launch1D(fn *cudart.Function, n uint64, args []unsafe.Pointer) error {
	const block = 256
	grid := uint32((n + block - 1) / block)
	if grid == 0 {
		grid = 1
	}
	return cudart.LaunchKernel(fn, grid, 1, 1, block, 1, 1, 0, 0, args)
}
