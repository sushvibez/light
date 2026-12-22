//go:build !nocuda && cgo

package cuda

import (
	_ "embed"
	"fmt"
	"unsafe"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/internal/registry"
)

//go:embed ptx/qwen4.ptx
var qwen4PTX []byte

func init() {
	modules = append(modules, &lazyModule{name: "qwen4", data: qwen4PTX})
	registry.Register(registry.Key{Op: "block_step", Dev: device.KindCUDA, DType: dtype.I64}, blockStepLauncher)
	registry.Register(registry.Key{Op: "sparse_block_rows", Dev: device.KindCUDA, DType: dtype.I64}, sparseBlockRowsLauncher)
	for dt, s := range map[dtype.DType]string{dtype.F32: "f32", dtype.BF16: "bf16"} {
		registry.Register(registry.Key{Op: "ngram_embed", Dev: device.KindCUDA, DType: dt}, ngramEmbedLauncher(s))
	}
}

// blockStepLauncher runs ops.BlockStep: Inputs pos, rows, start, block;
// Output the mask.
func blockStepLauncher(ctx *registry.Context) error {
	pos, rows, start, block, mask := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Output
	if err := cudart.SetDevice(mask.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("block_step")
	if err != nil {
		return err
	}
	pP, rP, sP, bP, mP := devPtr(pos), devPtr(rows), devPtr(start), devPtr(block), devPtr(mask)
	r, n := int32(ctx.Attrs["r"].(int)), int32(mask.NumElements())
	return Launch1D(fn, uint64(max(r, n)), []unsafe.Pointer{unsafe.Pointer(&pP), unsafe.Pointer(&rP), unsafe.Pointer(&sP),
		unsafe.Pointer(&bP), unsafe.Pointer(&mP), unsafe.Pointer(&r), unsafe.Pointer(&n)})
}

// sparseBlockRowsLauncher runs ops.SparseBlockRows: Inputs pick, pos, last;
// Output the rows.
func sparseBlockRowsLauncher(ctx *registry.Context) error {
	pick, pos, last, rows := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Output
	if err := cudart.SetDevice(rows.Device().Ordinal()); err != nil {
		return err
	}
	fn, err := GetKernel("sparse_block_rows")
	if err != nil {
		return err
	}
	kP, pP, rP, lP := devPtr(pick), devPtr(pos), devPtr(rows), devPtr(last)
	k, r, n, heads := int32(pick.NumElements()), int32(ctx.Attrs["r"].(int)), int32(ctx.Attrs["n"].(int)), int32(ctx.Attrs["heads"].(int))
	return Launch1D(fn, uint64(rows.NumElements()), []unsafe.Pointer{unsafe.Pointer(&kP), unsafe.Pointer(&pP), unsafe.Pointer(&rP),
		unsafe.Pointer(&lP), unsafe.Pointer(&k), unsafe.Pointer(&r), unsafe.Pointer(&n), unsafe.Pointer(&heads)})
}

// ngramMaxIDs is NG_MAX_IDS in qwen4.cu: the rows one launch looks up.
const ngramMaxIDs = 1024

// ngramEmbedLauncher runs ops.NgramEmbed: Inputs history, tokens,
// positions, the table's constants and shard addresses; Attrs the table.
// One block: a step looks up a few dozen rows.
func ngramEmbedLauncher(suffix string) registry.Kernel {
	return func(ctx *registry.Context) error {
		hist, tok, pos, consts, ptrs, out := ctx.Inputs[0], ctx.Inputs[1], ctx.Inputs[2], ctx.Inputs[3], ctx.Inputs[4], ctx.Output
		a := ctx.Attrs
		size, per, dim := int32(a["size"].(int)), int32(a["per_order"].(int)), int32(a["dim"].(int))
		eos, rps, scale := a["eos"].(int64), a["rows_per_shard"].(int64), a["scale"].(float32)
		fp8 := int32(0)
		if a["fp8"].(bool) {
			fp8 = 1
		}
		T := int32(pos.NumElements())
		if heads := int(size-1) * int(per); int(T)*heads > ngramMaxIDs {
			return fmt.Errorf("cuda ngram_embed: %d tokens of %d rows, more than %d", T, heads, ngramMaxIDs)
		}
		if err := cudart.SetDevice(out.Device().Ordinal()); err != nil {
			return err
		}
		fn, err := GetKernel("ngram_embed_" + suffix)
		if err != nil {
			return err
		}
		hP, tP, pP, cP, sP, oP := devPtr(hist), devPtr(tok), devPtr(pos), devPtr(consts), devPtr(ptrs), devPtr(out)
		args := []unsafe.Pointer{
			unsafe.Pointer(&hP), unsafe.Pointer(&tP), unsafe.Pointer(&pP), unsafe.Pointer(&T), unsafe.Pointer(&cP), unsafe.Pointer(&sP),
			unsafe.Pointer(&size), unsafe.Pointer(&per), unsafe.Pointer(&eos), unsafe.Pointer(&rps), unsafe.Pointer(&dim),
			unsafe.Pointer(&fp8), unsafe.Pointer(&scale), unsafe.Pointer(&oP),
		}
		return cudart.LaunchKernel(fn, 1, 1, 1, 256, 1, 1, 0, 0, args)
	}
}
