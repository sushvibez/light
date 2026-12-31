//go:build darwin && arm64 && !nometal

package metaldev

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/sushvibez/light/internal/ffi"
)

// Calling Objective-C without cgo.
//
// A message send is a plain C call of objc_msgSend(self, _cmd, args...).
// On arm64 objc_msgSend is a trampoline that jumps to the method with the
// argument registers untouched, so it must be called exactly as the
// method's own C prototype would be — NOT as a C variadic function (Apple's
// arm64 ABI passes variadic arguments on the stack, the method reads
// registers). ffi.Call does exactly that: self, _cmd and up to four
// integer / pointer arguments in X0–X5, the result from X0. Every method
// used here takes only integer, pointer or BOOL arguments, and returns an
// integer, pointer, BOOL or nothing:
//
//   - BOOL is a signed char on arm64: only the low byte of X0 is
//     meaningful, so results are masked (isYES).
//   - By-value structs over 16 bytes (MTLSize, three NSUIntegers) are
//     passed as a pointer to a caller-owned copy in the next integer
//     register (AAPCS64 B.4); dispatchThreadgroups does that. Struct
//     RETURNS over 16 bytes would need X8 (there is no objc_msgSend_stret
//     on arm64), which ffi.Call does not set, so no method returning a
//     large struct (e.g. -[MTLDevice maxThreadsPerThreadgroup]) is called.
//   - No float arguments are passed (kernel scalars go through setBytes).
//
// Memory management: methods named new… / alloc / copy return a +1
// reference that is release'd explicitly. Everything else (commandBuffer,
// computeCommandEncoder, NSError, localizedDescription, UTF8String) is
// autoreleased; such calls run inside withPool, a pushed autorelease pool
// on a locked OS thread (a pool belongs to one thread, and a goroutine
// could otherwise move between push and pop). Objects kept past the pool
// (the command buffer and its encoder) are retain'ed first.

type (
	id  uintptr
	sel uintptr
)

var (
	loadOnce sync.Once
	loadErr  error

	fnMsgSend   uintptr // objc_msgSend
	fnGetClass  uintptr // objc_getClass
	fnSelReg    uintptr // sel_registerName
	fnPoolPush  uintptr // objc_autoreleasePoolPush
	fnPoolPop   uintptr // objc_autoreleasePoolPop
	fnNewDevice uintptr // MTLCreateSystemDefaultDevice
)

// Library paths: the dyld shared cache serves these even though the files
// are not on disk on recent macOS.
const (
	libObjC        = "/usr/lib/libobjc.A.dylib"
	libFoundation  = "/System/Library/Frameworks/Foundation.framework/Foundation"
	libCoreGraphic = "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
	libMetal       = "/System/Library/Frameworks/Metal.framework/Metal"
)

func loadLibs() error {
	loadOnce.Do(func() {
		objc, err := ffi.Open(libObjC)
		if err != nil {
			loadErr = err
			return
		}
		if _, err := ffi.Open(libFoundation); err != nil {
			loadErr = err
			return
		}
		// Command-line tools (no AppKit) have been reported to get no
		// device from MTLCreateSystemDefaultDevice unless CoreGraphics is
		// loaded; loading it is harmless, so do it and ignore failure.
		_, _ = ffi.Open(libCoreGraphic)
		mtl, err := ffi.Open(libMetal)
		if err != nil {
			loadErr = err
			return
		}
		for _, s := range []struct {
			lib  *ffi.Lib
			name string
			dst  *uintptr
		}{
			{objc, "objc_msgSend", &fnMsgSend},
			{objc, "objc_getClass", &fnGetClass},
			{objc, "sel_registerName", &fnSelReg},
			{objc, "objc_autoreleasePoolPush", &fnPoolPush},
			{objc, "objc_autoreleasePoolPop", &fnPoolPop},
			{mtl, "MTLCreateSystemDefaultDevice", &fnNewDevice},
		} {
			if *s.dst, err = s.lib.Sym(s.name); err != nil {
				loadErr = err
				return
			}
		}
	})
	return loadErr
}

var selCache sync.Map // string -> sel

// selector returns the registered selector for name (cached).
func selector(name string) sel {
	if v, ok := selCache.Load(name); ok {
		return v.(sel)
	}
	b := cstr(name)
	s := sel(ffi.Call(fnSelReg, uintptr(unsafe.Pointer(&b[0])), 0, 0, 0, 0, 0))
	runtime.KeepAlive(b)
	if s == 0 {
		panic(fmt.Sprintf("metaldev: sel_registerName(%q) failed", name))
	}
	selCache.Store(name, s)
	return s
}

// class returns the Objective-C class named name, or 0.
func class(name string) id {
	b := cstr(name)
	c := id(ffi.Call(fnGetClass, uintptr(unsafe.Pointer(&b[0])), 0, 0, 0, 0, 0))
	runtime.KeepAlive(b)
	return c
}

func cstr(s string) []byte {
	b := make([]byte, len(s)+1)
	copy(b, s)
	return b
}

// msg0 … msg4 send a message with that many integer / pointer arguments.
// They are go:uintptrescapes so a caller may write uintptr(unsafe.Pointer(&x))
// in the argument list: x is then heap-allocated and kept alive for the
// call (a stack copy could otherwise move under the converted address).

//go:uintptrescapes
func msg0(o id, s sel) uintptr {
	return ffi.Call(fnMsgSend, uintptr(o), uintptr(s), 0, 0, 0, 0)
}

//go:uintptrescapes
func msg1(o id, s sel, a uintptr) uintptr {
	return ffi.Call(fnMsgSend, uintptr(o), uintptr(s), a, 0, 0, 0)
}

//go:uintptrescapes
func msg2(o id, s sel, a, b uintptr) uintptr {
	return ffi.Call(fnMsgSend, uintptr(o), uintptr(s), a, b, 0, 0)
}

//go:uintptrescapes
func msg3(o id, s sel, a, b, c uintptr) uintptr {
	return ffi.Call(fnMsgSend, uintptr(o), uintptr(s), a, b, c, 0)
}

// isYES reads a BOOL result: only the low byte is defined.
func isYES(r uintptr) bool { return r&0xff != 0 }

func retain(o id) {
	if o != 0 {
		msg0(o, selRetain)
	}
}

func release(o id) {
	if o != 0 {
		msg0(o, selRelease)
	}
}

// withPool runs fn inside an autorelease pool on a locked OS thread.
func withPool(fn func()) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	p := ffi.Call(fnPoolPush, 0, 0, 0, 0, 0, 0)
	defer ffi.Call(fnPoolPop, p, 0, 0, 0, 0, 0)
	fn()
}

// nsString makes a +1 NSString holding s (UTF-8). Release it after use.
func nsString(s string) id {
	b := []byte(s)
	if len(b) == 0 {
		b = []byte{0}
	}
	obj := id(msg0(class("NSString"), selector("alloc")))
	str := id(msg3(obj, selector("initWithBytes:length:encoding:"),
		uintptr(unsafe.Pointer(&b[0])), uintptr(len(s)), nsUTF8StringEncoding))
	runtime.KeepAlive(b)
	return str
}

const nsUTF8StringEncoding = 4

// goString copies an NSString's UTF-8 bytes. Call inside withPool
// (UTF8String's buffer is autoreleased).
func goString(str id) string {
	if str == 0 {
		return ""
	}
	return goCString(msg0(str, selector("UTF8String")))
}

// goCString copies a NUL-terminated C string owned by native code.
func goCString(p uintptr) string {
	if p == 0 {
		return ""
	}
	base := *(*unsafe.Pointer)(unsafe.Pointer(&p))
	n := 0
	for *(*byte)(unsafe.Add(base, n)) != 0 {
		n++
	}
	return string(unsafe.Slice((*byte)(base), n))
}

// errorText is an NSError's localizedDescription (inside withPool).
func errorText(e id) string {
	if e == 0 {
		return "unknown error"
	}
	return goString(id(msg0(e, selector("localizedDescription"))))
}

// Selectors used on hot paths, registered once at load.
var (
	selRetain, selRelease                         sel
	selCommandBuffer, selComputeEncoder           sel
	selSetPipeline, selSetBuffer, selSetBytes     sel
	selDispatch, selEndEncoding, selCommit        sel
	selWait, selStatus, selError, selContents     sel
	selNewBuffer, selNewQueue                     sel
	selNewLibrary, selNewFunction, selNewPipeline sel
	selMaxThreads, selExecWidth                   sel
)

func registerSelectors() {
	selRetain = selector("retain")
	selRelease = selector("release")
	selCommandBuffer = selector("commandBuffer")
	selComputeEncoder = selector("computeCommandEncoder")
	selSetPipeline = selector("setComputePipelineState:")
	selSetBuffer = selector("setBuffer:offset:atIndex:")
	selSetBytes = selector("setBytes:length:atIndex:")
	selDispatch = selector("dispatchThreadgroups:threadsPerThreadgroup:")
	selEndEncoding = selector("endEncoding")
	selCommit = selector("commit")
	selWait = selector("waitUntilCompleted")
	selStatus = selector("status")
	selError = selector("error")
	selContents = selector("contents")
	selNewBuffer = selector("newBufferWithLength:options:")
	selNewQueue = selector("newCommandQueue")
	selNewLibrary = selector("newLibraryWithSource:options:error:")
	selNewFunction = selector("newFunctionWithName:")
	selNewPipeline = selector("newComputePipelineStateWithFunction:error:")
	selMaxThreads = selector("maxTotalThreadsPerThreadgroup")
	selExecWidth = selector("threadExecutionWidth")
}

// mtlSize mirrors MTLSize: three NSUIntegers (24 bytes, passed by pointer).
type mtlSize struct{ w, h, d uint64 }

var _ = [1]struct{}{}[unsafe.Sizeof(mtlSize{})-24]
