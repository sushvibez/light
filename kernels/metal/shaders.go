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

// source returns the MSL of library lib: shaders/common.metal followed by
// shaders/<lib>.metal (MSL compiled from a string cannot #include files).
func source(lib string) string {
	srcMu.Lock()
	defer srcMu.Unlock()
	if s, ok := srcCache[lib]; ok {
		return s
	}
	common, err := shaderFS.ReadFile("shaders/common.metal")
	if err != nil {
		panic(fmt.Sprintf("metal: missing embedded shaders/common.metal: %v", err))
	}
	body, err := shaderFS.ReadFile("shaders/" + lib + ".metal")
	if err != nil {
		panic(fmt.Sprintf("metal: missing embedded shader %q: %v", lib, err))
	}
	s := string(common) + "\n#line 1 \"" + lib + ".metal\"\n" + string(body)
	srcCache[lib] = s
	return s
}
