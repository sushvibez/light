// Command opmatrix prints the op × device × dtype coverage matrix from the
// live kernel registry. It is the source for the "Kernel coverage" section of
// STATUS.md (§3): run it after adding kernels and paste the table.
//
//	go run ./scripts/opmatrix              # CPU + CUDA (default build)
//	go run ./scripts/opmatrix              # includes the WebGPU column
//	go run ./scripts/opmatrix -md          # markdown table
package main

import (
	"flag"
	"fmt"
	"os"
	"sort"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/registry"
	_ "github.com/sushvibez/light/ops" // links kernels/cpu, kernels/cuda and kernels/webgpu
)

var kinds = []device.Kind{device.KindCPU, device.KindCUDA, device.KindWebGPU}

func main() {
	md := flag.Bool("md", false, "emit a markdown table")
	flag.Parse()

	byOp := map[string]map[device.Kind][]string{}
	for _, k := range registry.Registered() {
		if byOp[k.Op] == nil {
			byOp[k.Op] = map[device.Kind][]string{}
		}
		byOp[k.Op][k.Dev] = append(byOp[k.Op][k.Dev], k.DType.String())
	}
	ops := make([]string, 0, len(byOp))
	for op := range byOp {
		ops = append(ops, op)
	}
	sort.Strings(ops)
	for _, op := range ops {
		for _, dts := range byOp[op] {
			sort.Slice(dts, func(i, j int) bool {
				if ri, rj := dtypeRank(dts[i]), dtypeRank(dts[j]); ri != rj {
					return ri < rj
				}
				return dts[i] < dts[j]
			})
		}
	}

	w := os.Stdout
	if *md {
		fmt.Fprintln(w, "| Op | CPU | CUDA | WebGPU |")
		fmt.Fprintln(w, "|----|-----|------|--------|")
	}
	cpuOnly := 0
	for _, op := range ops {
		row := byOp[op]
		if len(row[device.KindCUDA]) == 0 {
			cpuOnly++
		}
		if *md {
			fmt.Fprintf(w, "| `%s` | %s | %s | %s |\n", op,
				cell(row[device.KindCPU]), cell(row[device.KindCUDA]), cell(row[device.KindWebGPU]))
			continue
		}
		fmt.Fprintf(w, "%-24s cpu=%-28s cuda=%-20s webgpu=%s\n", op,
			strings.Join(row[device.KindCPU], ","), strings.Join(row[device.KindCUDA], ","),
			strings.Join(row[device.KindWebGPU], ","))
	}
	fmt.Fprintf(os.Stderr, "%d ops, %d without a CUDA kernel\n", len(ops), cpuOnly)
}

func cell(dts []string) string {
	if len(dts) == 0 {
		return "—"
	}
	return strings.Join(dts, " ")
}

// dtypeOrder is the column order of the dtypes in a cell: floats by
// width, unsigned then signed integers, FP8, then the GGUF block types.
var dtypeOrder = []string{"F16", "BF16", "F32", "F64", "U8", "U16", "U32", "I8", "I16", "I32", "I64", "U64", "F8E4M3",
	"Q2_K", "Q3_K", "Q4_0", "Q4_1", "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0", "Q8_1", "Q8_K"}

func dtypeRank(s string) int {
	for i, d := range dtypeOrder {
		if d == s {
			return i
		}
	}
	return len(dtypeOrder)
}
