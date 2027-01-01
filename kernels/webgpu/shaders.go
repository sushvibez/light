//go:build !nowebgpu

package webgpu

import (
	"embed"
	"fmt"
	"strings"
)

//go:embed shaders/*.wgsl
var shaderFS embed.FS

// shader returns the embedded WGSL source for name (without extension),
// with shaders/sincos.wgsl appended when it calls light_sincos.
func shader(name string) string {
	b, err := shaderFS.ReadFile("shaders/" + name + ".wgsl")
	if err != nil {
		panic(fmt.Sprintf("webgpu: missing embedded shader %q: %v", name, err))
	}
	src := string(b)
	if name != "sincos" && strings.Contains(src, "light_sincos(") {
		src += "\n" + shader("sincos")
	}
	return src
}
