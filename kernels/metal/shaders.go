//go:build darwin && arm64 && !nometal

package metal

import (
	"embed"
	"fmt"
	"sync"
)

//go:embed shaders/*.metal
var shaderFS embed.FS

var (
	srcMu    sync.Mutex
	srcCache = map[string]string{}
)

// libDeps are the shader files a library needs between common.metal and
// its own file. The 16-bit and FP8 kernels live in libraries of their own,
// so a compile error there cannot take the F32 kernels down with it.
var libDeps = map[string][]string{
	"ew16":    {"elementwise", "f16util"},
	"norm16":  {"f16util"},
	"mmx":     {"f16util"},
	"conv16":  {"f16util"},
	"fp8":     {"f16util"},
	"attn16":  {"f16util"},
	"conv16b": {"f16util"},
	"gnorm16": {"f16util"},
	"index":   {"f16util"},
	"castx":   {"f16util"},
}

// source returns the MSL of library lib: shaders/common.metal, the files
// of libDeps[lib], then shaders/<lib>.metal (MSL compiled from a string
// cannot #include files).
func source(lib string) string {
	srcMu.Lock()
	defer srcMu.Unlock()
	if s, ok := srcCache[lib]; ok {
		return s
	}
	read := func(name string) string {
		b, err := shaderFS.ReadFile("shaders/" + name + ".metal")
		if err != nil {
			panic(fmt.Sprintf("metal: missing embedded shader %q: %v", name, err))
		}
		return "\n#line 1 \"" + name + ".metal\"\n" + string(b)
	}
	s := read("common")
	for _, dep := range libDeps[lib] {
		s += read(dep)
	}
	s += read(lib)
	srcCache[lib] = s
	return s
}
