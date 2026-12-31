// Package safetensors implements a pure-Go reader for Hugging Face's
// safetensors file format.
//
// Layout:
//
//	[ 8 bytes LE uint64: header_len ]
//	[ header_len bytes: JSON header ]
//	[ remainder: concatenated tensor data ]
//
// The JSON header maps each tensor name to {dtype, shape, data_offsets}
// where data_offsets are [start, end) byte ranges inside the data section
// (i.e. relative to the first byte AFTER the header).
package safetensors

import (
	"bytes"
	"cmp"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"math"
	"runtime"
	"slices"
	"strings"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/dtype"
	"github.com/sushvibez/light/tensor"
)

// tensorInfo is the JSON entry for a single tensor in the header.
type tensorInfo struct {
	DType       string `json:"dtype"`
	Shape       []int  `json:"shape"`
	DataOffsets [2]int `json:"data_offsets"`
}

// maxHeaderLen bounds the JSON header when the input's size is unknown
// (upstream safetensors uses the same 100 MB limit); with a known size the
// header must also fit inside the input. Either way the header buffer is
// never sized by an unchecked 64-bit field.
const maxHeaderLen = 100_000_000

// readerSize reports the total size of r when it can be learned cheaply
// (bytes.Reader, io.SectionReader, *os.File), else -1.
func readerSize(r io.ReaderAt) int64 {
	switch v := r.(type) {
	case interface{ Size() int64 }:
		return v.Size()
	case interface{ Stat() (fs.FileInfo, error) }:
		if fi, err := v.Stat(); err == nil && fi.Mode().IsRegular() {
			return fi.Size()
		}
	}
	return -1
}

// Header parses and returns just the JSON header of a safetensors file,
// without loading any tensor bytes. Useful for listing contents.
func Header(r io.ReaderAt) (map[string]tensorInfo, map[string]string, error) {
	infos, meta, _, _, err := readHeader(r, readerSize(r))
	return infos, meta, err
}

// readHeader parses the header of an input of the given total size (-1 if
// unknown) and returns the byte offset where tensor data starts and the
// data section's length (-1 if unknown).
func readHeader(r io.ReaderAt, size int64) (map[string]tensorInfo, map[string]string, int64, int64, error) {
	var lenBuf [8]byte
	if _, err := r.ReadAt(lenBuf[:], 0); err != nil {
		return nil, nil, 0, 0, fmt.Errorf("safetensors: read header length: %w", err)
	}
	rawLen := binary.LittleEndian.Uint64(lenBuf[:])
	limit := uint64(maxHeaderLen)
	if size >= 8 {
		limit = uint64(size - 8)
	}
	if rawLen == 0 || rawLen > limit {
		return nil, nil, 0, 0, fmt.Errorf("safetensors: implausible header length %d", rawLen)
	}
	headerLen := int64(rawLen)
	buf := make([]byte, headerLen)
	if _, err := r.ReadAt(buf, 8); err != nil {
		return nil, nil, 0, 0, fmt.Errorf("safetensors: read header: %w", err)
	}
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(buf, &raw); err != nil {
		return nil, nil, 0, 0, fmt.Errorf("safetensors: parse header JSON: %w", err)
	}
	tensors := make(map[string]tensorInfo, len(raw))
	var metadata map[string]string
	for name, msg := range raw {
		if name == "__metadata__" {
			if err := json.Unmarshal(msg, &metadata); err != nil {
				return nil, nil, 0, 0, fmt.Errorf("safetensors: parse __metadata__: %w", err)
			}
			continue
		}
		var info tensorInfo
		if err := json.Unmarshal(msg, &info); err != nil {
			return nil, nil, 0, 0, fmt.Errorf("safetensors: parse %q: %w", name, err)
		}
		// Complex tensors (torch complex64 / complex128 buffers, such as
		// the rope_phases TRELLIS.2-style flows save) load as their real
		// view (torch.view_as_real): F32 / F64 with a trailing axis of 2.
		switch strings.ToUpper(info.DType) {
		case "C64":
			info.DType, info.Shape = "F32", append(slices.Clone(info.Shape), 2)
		case "C128":
			info.DType, info.Shape = "F64", append(slices.Clone(info.Shape), 2)
		}
		tensors[name] = info
	}
	dataStart := 8 + headerLen
	dataLen := int64(-1)
	if size >= 0 {
		dataLen = size - dataStart
	}
	return tensors, metadata, dataStart, dataLen, nil
}

// checkEntry validates one header entry before any allocation or slicing:
// a known dtype, non-negative dims whose element and byte counts don't
// overflow, ordered non-negative offsets spanning exactly those bytes, and
// (when dataLen >= 0) a range inside the data section. It returns the
// dtype and element count.
func checkEntry(name string, info tensorInfo, dataLen int64) (dtype.DType, int, error) {
	dt, err := parseDType(info.DType)
	if err != nil {
		return 0, 0, fmt.Errorf("safetensors: tensor %q: %w", name, err)
	}
	n := 1
	for i, d := range info.Shape {
		if d < 0 {
			return 0, 0, fmt.Errorf("safetensors: tensor %q: negative dim %d at axis %d", name, d, i)
		}
		if d != 0 && n > math.MaxInt/d {
			return 0, 0, fmt.Errorf("safetensors: tensor %q: shape %v overflows", name, info.Shape)
		}
		n *= d
	}
	if n > math.MaxInt/dt.Size() {
		return 0, 0, fmt.Errorf("safetensors: tensor %q: %v %v byte size overflows", name, dt, info.Shape)
	}
	nBytes := n * dt.Size()
	lo, hi := info.DataOffsets[0], info.DataOffsets[1]
	if lo < 0 || hi < lo {
		return 0, 0, fmt.Errorf("safetensors: tensor %q: bad byte range [%d, %d)", name, lo, hi)
	}
	if hi-lo != nBytes {
		return 0, 0, fmt.Errorf("safetensors: tensor %q: header says %d bytes, shape/dtype imply %d", name, hi-lo, nBytes)
	}
	if dataLen >= 0 && int64(hi) > dataLen {
		return 0, 0, fmt.Errorf("safetensors: tensor %q: byte range [%d, %d) past the %d-byte data section", name, lo, hi, dataLen)
	}
	return dt, n, nil
}

// Load reads all tensors in the file and allocates them on the given device.
func Load(r io.ReaderAt, dev device.Device) (map[string]*tensor.Tensor, map[string]string, error) {
	infos, metadata, dataStart, dataLen, err := readHeader(r, readerSize(r))
	if err != nil {
		return nil, nil, err
	}
	for name, info := range infos {
		if _, _, err := checkEntry(name, info, dataLen); err != nil {
			return nil, nil, err
		}
	}
	out := make(map[string]*tensor.Tensor, len(infos))
	for name, info := range infos {
		t, err := readEntry(r, name, info, dataStart, dev)
		if err != nil {
			return nil, nil, err
		}
		out[name] = t
	}
	return out, metadata, nil
}

// readEntry reads one entry already accepted by checkEntry.
func readEntry(r io.ReaderAt, name string, info tensorInfo, dataStart int64, dev device.Device) (*tensor.Tensor, error) {
	dt, _ := parseDType(info.DType)
	buf := make([]byte, info.DataOffsets[1]-info.DataOffsets[0])
	if _, err := r.ReadAt(buf, dataStart+int64(info.DataOffsets[0])); err != nil {
		return nil, fmt.Errorf("safetensors: read %q: %w", name, err)
	}
	t, err := tensor.FromBytes(buf, dt, info.Shape, dev)
	if err != nil {
		return nil, fmt.Errorf("safetensors: build %q: %w", name, err)
	}
	return t, nil
}

// LoadTensor loads only one named tensor, avoiding allocation for the rest.
// Useful for very large files where you only need a subset of the tensors.
func LoadTensor(r io.ReaderAt, name string, dev device.Device) (*tensor.Tensor, error) {
	infos, _, dataStart, dataLen, err := readHeader(r, readerSize(r))
	if err != nil {
		return nil, err
	}
	info, ok := infos[name]
	if !ok {
		return nil, fmt.Errorf("safetensors: no tensor named %q", name)
	}
	if _, _, err := checkEntry(name, info, dataLen); err != nil {
		return nil, err
	}
	return readEntry(r, name, info, dataStart, dev)
}

// Write serialises a map of tensors to the safetensors format, laid out as
// WriteStream lays it out (deterministic, every tensor aligned for
// zero-copy mapping).
//
// Only CPU tensors are supported; callers should `t.To(device.CPU())` first.
func Write(w io.Writer, tensors map[string]*tensor.Tensor, metadata map[string]string) error {
	// Pre-validate: all tensors must be CPU and contiguous.
	entries := make([]Entry, 0, len(tensors))
	for n, t := range tensors {
		if t.Device().Kind() != device.KindCPU {
			return fmt.Errorf("safetensors.Write: tensor %q not on CPU", n)
		}
		if !t.IsContiguous() || t.Offset() != 0 {
			return fmt.Errorf("safetensors.Write: tensor %q not contiguous", n)
		}
		entries = append(entries, Entry{Name: n, DType: t.DType(), Shape: t.Shape().Dims(),
			Data: func() (*tensor.Tensor, error) { return t, nil }})
	}
	return WriteStream(w, entries, metadata)
}

// Entry is one tensor for WriteStream: its name, dtype and shape go into
// the header up front; Data produces the tensor (contiguous, on the CPU, of
// that dtype and shape) only when the writer reaches it, so a converter can
// stream a checkpoint larger than memory one tensor at a time.
type Entry struct {
	Name  string
	DType dtype.DType
	Shape []int
	Data  func() (*tensor.Tensor, error)
}

// WriteStream writes entries in the layout Hugging Face's Python
// implementation uses: tensors ordered by element size (largest first),
// then name, and the JSON header padded with spaces to a multiple of 8
// bytes. Every tensor then starts at a multiple of its element size from
// the file's start, so LoadFiles maps all of them in place (no copy).
func WriteStream(w io.Writer, entries []Entry, metadata map[string]string) error {
	entries = slices.Clone(entries)
	seen := make(map[string]bool, len(entries))
	for _, e := range entries {
		if e.Name == "__metadata__" {
			return fmt.Errorf("safetensors.Write: tensor name %q is reserved", e.Name)
		}
		if seen[e.Name] {
			return fmt.Errorf("safetensors.Write: tensor %q listed twice", e.Name)
		}
		seen[e.Name] = true
		if dtypeString(e.DType) == "UNKNOWN" {
			return fmt.Errorf("safetensors.Write: tensor %q: dtype %v has no safetensors encoding", e.Name, e.DType)
		}
	}
	slices.SortFunc(entries, func(a, b Entry) int {
		if c := cmp.Compare(b.DType.Size(), a.DType.Size()); c != 0 {
			return c
		}
		return strings.Compare(a.Name, b.Name)
	})
	type info struct {
		DType       string `json:"dtype"`
		Shape       []int  `json:"shape"`
		DataOffsets [2]int `json:"data_offsets"`
	}
	header := make(map[string]any, len(entries)+1)
	if len(metadata) > 0 {
		header["__metadata__"] = metadata
	}
	sizes := make([]int, len(entries))
	offset := 0
	for i, e := range entries {
		n := 1
		for _, d := range e.Shape {
			n *= d
		}
		sizes[i] = e.DType.ByteSize(n)
		shape := e.Shape
		if shape == nil {
			shape = []int{}
		}
		header[e.Name] = info{DType: dtypeString(e.DType), Shape: shape, DataOffsets: [2]int{offset, offset + sizes[i]}}
		offset += sizes[i]
	}
	headerJSON, err := json.Marshal(header)
	if err != nil {
		return err
	}
	if pad := (8 - (len(headerJSON) % 8)) % 8; pad > 0 {
		headerJSON = append(headerJSON, bytes.Repeat([]byte{' '}, pad)...)
	}
	// Write: [8-byte length][header JSON][tensor data]
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(headerJSON)))
	if _, err := w.Write(lenBuf[:]); err != nil {
		return err
	}
	if _, err := w.Write(headerJSON); err != nil {
		return err
	}
	for i, e := range entries {
		t, err := e.Data()
		if err != nil {
			return fmt.Errorf("safetensors.Write: tensor %q: %w", e.Name, err)
		}
		if t.Device().Kind() != device.KindCPU || !t.IsContiguous() || t.Offset() != 0 {
			return fmt.Errorf("safetensors.Write: tensor %q not contiguous on the CPU", e.Name)
		}
		if t.DType() != e.DType || !slices.Equal(t.Shape().Dims(), e.Shape) {
			return fmt.Errorf("safetensors.Write: tensor %q is %v %v, header says %v %v", e.Name, t.DType(), t.Shape(), e.DType, e.Shape)
		}
		// Exactly the logical bytes: a prefix view (offset 0, contiguous)
		// can sit on a larger backing allocation whose tail must not leak
		// into the file and shift every later tensor off its offsets.
		_, err = w.Write(t.Storage().CPUBytes()[:sizes[i]])
		runtime.KeepAlive(t) // the bytes may be a file mapping t's cleanup unmaps
		if err != nil {
			return err
		}
	}
	return nil
}

// --- helpers ---

// ParseDType maps a header dtype name ("F32", "BF16", "F8_E4M3", ...) to
// its DType, for tools that plan a rewrite from Header alone.
func ParseDType(s string) (dtype.DType, error) { return parseDType(s) }

func parseDType(s string) (dtype.DType, error) {
	switch strings.ToUpper(s) {
	case "F64":
		return dtype.F64, nil
	case "F32":
		return dtype.F32, nil
	case "F16":
		return dtype.F16, nil
	case "BF16":
		return dtype.BF16, nil
	case "F8_E4M3":
		return dtype.F8E4M3, nil
	case "F8_E8M0":
		// Power-of-two block scales (UE8M0: 2^(b-127), 0xFF NaN), as
		// DeepSeek-V4.1's ue8m0 checkpoints store them: loaded as their raw
		// bytes, decoded by the model that reads them.
		return dtype.U8, nil
	case "I64":
		return dtype.I64, nil
	case "I32":
		return dtype.I32, nil
	case "I16":
		return dtype.I16, nil
	case "I8":
		return dtype.I8, nil
	case "U8":
		return dtype.U8, nil
	case "BOOL":
		// One byte per flag (0 or 1), as torch saves bool buffers such
		// as vector-quantize's "initted": loaded as U8.
		return dtype.U8, nil
	case "U16":
		return dtype.U16, nil
	case "U32":
		return dtype.U32, nil
	case "U64":
		return dtype.U64, nil
	}
	return 0, fmt.Errorf("unsupported safetensors dtype %q", s)
}

func dtypeString(dt dtype.DType) string {
	switch dt {
	case dtype.F64:
		return "F64"
	case dtype.F32:
		return "F32"
	case dtype.F16:
		return "F16"
	case dtype.BF16:
		return "BF16"
	case dtype.F8E4M3:
		return "F8_E4M3"
	case dtype.I64:
		return "I64"
	case dtype.I32:
		return "I32"
	case dtype.I16:
		return "I16"
	case dtype.I8:
		return "I8"
	case dtype.U8:
		return "U8"
	case dtype.U16:
		return "U16"
	case dtype.U32:
		return "U32"
	case dtype.U64:
		return "U64"
	}
	return "UNKNOWN"
}
