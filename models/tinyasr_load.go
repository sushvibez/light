package models

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/sushvibez/light/hub"
)

// tinyASRFile is a TinyASR recognizer as stored: the integer settings, the
// text settings (language codes and writing rules), every tensor as f32
// (integer weights dequantized) and the token pieces. It comes from a .tzf
// runtime file (TZF1-TZF7, optionally gzipped) or from a float32
// checkpoint folder (config.json + model.safetensors + tokens.json).
type tinyASRFile struct {
	Magic  string
	Cfg    map[string]int
	Text   map[string]string
	T      map[string]tinyASRTensor
	Pieces []string
	// Quantized counts the tensors that were stored as integer codes.
	Quantized int
}

type tinyASRTensor struct {
	Dims []int
	Data []float32
}

func (t tinyASRTensor) numel() int {
	n := 1
	for _, d := range t.Dims {
		n *= d
	}
	return n
}

// readTinyASRTZF parses a .tzf file (gzipped when it starts with the gzip
// magic): the layout of the release's export_tzf.py / export_tzf2.py. Int8
// and int4 codes with f16 or f32 scales per group are dequantized to f32
// exactly as the release's model_io.read_tzf does.
func readTinyASRTZF(path string) (*tinyASRFile, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(raw) > 2 && raw[0] == 0x1f && raw[1] == 0x8b {
		zr, err := gzip.NewReader(bytes.NewReader(raw))
		if err != nil {
			return nil, fmt.Errorf("tinyasr: %s: %w", path, err)
		}
		if raw, err = io.ReadAll(zr); err != nil {
			return nil, fmt.Errorf("tinyasr: %s: %w", path, err)
		}
	}
	f, err := parseTinyASRTZF(raw)
	if err != nil {
		return nil, fmt.Errorf("tinyasr: %s: %w", path, err)
	}
	return f, nil
}

type tzfReader struct {
	b   []byte
	pos int
	err error
}

func (r *tzfReader) take(n int) []byte {
	if r.err != nil {
		return nil
	}
	if n < 0 || r.pos+n > len(r.b) {
		r.err = errors.New("model file: truncated")
		return nil
	}
	s := r.b[r.pos : r.pos+n]
	r.pos += n
	return s
}

func (r *tzfReader) u8() int {
	b := r.take(1)
	if b == nil {
		return 0
	}
	return int(b[0])
}

func (r *tzfReader) u16() int {
	b := r.take(2)
	if b == nil {
		return 0
	}
	return int(binary.LittleEndian.Uint16(b))
}

func (r *tzfReader) u32() int {
	b := r.take(4)
	if b == nil {
		return 0
	}
	return int(binary.LittleEndian.Uint32(b))
}

func (r *tzfReader) i32() int {
	b := r.take(4)
	if b == nil {
		return 0
	}
	return int(int32(binary.LittleEndian.Uint32(b)))
}

func (r *tzfReader) str() string { return string(r.take(r.u16())) }

func (r *tzfReader) align4() { r.take((4 - r.pos%4) % 4) }

func parseTinyASRTZF(b []byte) (*tinyASRFile, error) {
	r := &tzfReader{b: b}
	magic := string(r.take(4))
	var v2, v3 bool
	switch magic {
	case "TZF1":
	case "TZF2":
		v2 = true
	case "TZF3", "TZF4", "TZF5", "TZF6", "TZF7":
		v2, v3 = true, true
	default:
		return nil, errors.New("not a tinyasr model file (TZF1-TZF7)")
	}
	f := &tinyASRFile{Magic: magic, Cfg: map[string]int{}, Text: map[string]string{}, T: map[string]tinyASRTensor{}}
	for n := r.u32(); n > 0 && r.err == nil; n-- {
		k := r.str()
		f.Cfg[k] = r.i32()
	}
	if v3 {
		for n := r.u32(); n > 0 && r.err == nil; n-- {
			k := r.str()
			f.Text[k] = r.str()
		}
	}
	for n := r.u32(); n > 0 && r.err == nil; n-- {
		k := r.str()
		integer := v2 && r.u8() == 1
		nd := r.u8()
		dims := make([]int, nd)
		count := 1
		for i := range dims {
			dims[i] = r.u32()
			count *= dims[i]
		}
		if r.err != nil {
			break
		}
		if !integer {
			r.align4()
			raw := r.take(4 * count)
			if r.err != nil {
				break
			}
			v := make([]float32, count)
			for i := range v {
				v[i] = math.Float32frombits(binary.LittleEndian.Uint32(raw[4*i:]))
			}
			f.T[k] = tinyASRTensor{dims, v}
			continue
		}
		bits, group, st := r.u8(), r.u32(), r.u8()
		if nd == 0 || count == 0 || group == 0 {
			return nil, fmt.Errorf("model file: bad integer tensor %s", k)
		}
		r.align4()
		rows := dims[0]
		cols := count / rows
		row := (cols + group - 1) / group * group
		total := rows * row
		var rawLen int
		switch bits {
		case 8:
			rawLen = total
		case 4:
			rawLen = (total + 1) / 2
		default:
			return nil, fmt.Errorf("model file: %d-bit integers in %s", bits, k)
		}
		codes := r.take(rawLen)
		r.align4()
		ns := total / group
		sw := 4
		if st == 1 {
			sw = 2
		}
		sraw := r.take(ns * sw)
		if r.err != nil {
			break
		}
		scale := make([]float32, ns)
		for i := range scale {
			if st == 1 {
				scale[i] = f16ToF32(binary.LittleEndian.Uint16(sraw[2*i:]))
			} else {
				scale[i] = math.Float32frombits(binary.LittleEndian.Uint32(sraw[4*i:]))
			}
		}
		v := make([]float32, count)
		for rr := 0; rr < rows; rr++ {
			for c := 0; c < cols; c++ {
				i := rr*row + c
				var q int
				if bits == 8 {
					q = int(int8(codes[i]))
				} else {
					by := codes[i/2]
					if i%2 == 0 {
						q = int(by&15) - 8
					} else {
						q = int(by>>4) - 8
					}
				}
				v[rr*cols+c] = float32(q) * scale[rr*(row/group)+c/group]
			}
		}
		f.T[k] = tinyASRTensor{dims, v}
		f.Quantized++
	}
	np := r.u32()
	for i := 0; i < np && r.err == nil; i++ {
		f.Pieces = append(f.Pieces, r.str())
	}
	if r.err != nil {
		return nil, r.err
	}
	return f, nil
}

// f16ToF32 widens an IEEE half to float32 (subnormals included).
func f16ToF32(h uint16) float32 {
	s, e, m := uint32(h>>15), uint32(h>>10)&0x1f, uint32(h&0x3ff)
	var bits uint32
	switch {
	case e == 0 && m == 0:
		bits = s << 31
	case e == 0:
		ee := uint32(127 - 15 + 1)
		for m&0x400 == 0 {
			m <<= 1
			ee--
		}
		bits = s<<31 | ee<<23 | (m&0x3ff)<<13
	case e == 31:
		bits = s<<31 | 0xff<<23 | m<<13
	default:
		bits = s<<31 | (e+127-15)<<23 | m<<13
	}
	return math.Float32frombits(bits)
}

// tinyASRFolderConfig is a float32 checkpoint folder's config.json.
type tinyASRFolderConfig struct {
	Format        string                     `json:"format"`
	Architecture  string                     `json:"architecture"`
	RuntimeConfig map[string]json.RawMessage `json:"runtime_config"`
	TextConfig    map[string]string          `json:"text_config"`
}

// IsTinyASRFolder reports whether dir holds a TinyASR float32 checkpoint
// (config.json with a "TZF" format and runtime_config).
func IsTinyASRFolder(dir string) bool {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return false
	}
	var c tinyASRFolderConfig
	return json.Unmarshal(raw, &c) == nil && strings.HasPrefix(c.Format, "TZF") && len(c.RuntimeConfig) > 0
}

// readTinyASRFolder loads a float32 checkpoint folder: config.json's
// runtime_config / text_config, model.safetensors (or
// model.dequantized.safetensors) and tokens.json.
func readTinyASRFolder(dir string) (*tinyASRFile, error) {
	raw, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	var c tinyASRFolderConfig
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, fmt.Errorf("tinyasr: config.json: %w", err)
	}
	if c.Architecture != "" && c.Architecture != "zipformer" {
		return nil, fmt.Errorf("tinyasr: architecture %q is not supported yet (zipformer only)", c.Architecture)
	}
	f := &tinyASRFile{Magic: c.Format, Cfg: map[string]int{}, Text: map[string]string{}, T: map[string]tinyASRTensor{}}
	for k, v := range c.RuntimeConfig {
		var n int
		if err := json.Unmarshal(v, &n); err != nil {
			return nil, fmt.Errorf("tinyasr: runtime_config %s: %w", k, err)
		}
		f.Cfg[k] = n
	}
	for k, v := range c.TextConfig {
		f.Text[k] = v
	}
	tp := filepath.Join(dir, "tokens.json")
	traw, err := os.ReadFile(tp)
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(traw, &f.Pieces); err != nil {
		return nil, fmt.Errorf("tinyasr: tokens.json: %w", err)
	}
	wp := filepath.Join(dir, "model.safetensors")
	if _, err := os.Stat(wp); err != nil {
		wp = filepath.Join(dir, "model.dequantized.safetensors")
	}
	if err := readF32Safetensors(wp, f.T); err != nil {
		return nil, err
	}
	return f, nil
}

// readF32Safetensors reads every F32 tensor of a safetensors file into t.
func readF32Safetensors(path string, t map[string]tinyASRTensor) error {
	raw, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if len(raw) < 8 {
		return fmt.Errorf("tinyasr: %s: truncated", path)
	}
	n := int(binary.LittleEndian.Uint64(raw))
	if 8+n > len(raw) {
		return fmt.Errorf("tinyasr: %s: truncated header", path)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw[8:8+n], &hdr); err != nil {
		return fmt.Errorf("tinyasr: %s: %w", path, err)
	}
	data := raw[8+n:]
	for k, v := range hdr {
		if k == "__metadata__" {
			continue
		}
		var e struct {
			Dtype   string `json:"dtype"`
			Shape   []int  `json:"shape"`
			Offsets [2]int `json:"data_offsets"`
		}
		if err := json.Unmarshal(v, &e); err != nil {
			return fmt.Errorf("tinyasr: %s: %s: %w", path, k, err)
		}
		if e.Dtype != "F32" {
			continue
		}
		a, b := e.Offsets[0], e.Offsets[1]
		if a < 0 || b > len(data) || a > b || (b-a)%4 != 0 {
			return fmt.Errorf("tinyasr: %s: %s: bad offsets", path, k)
		}
		vals := make([]float32, (b-a)/4)
		for i := range vals {
			vals[i] = math.Float32frombits(binary.LittleEndian.Uint32(data[a+4*i:]))
		}
		t[k] = tinyASRTensor{append([]int(nil), e.Shape...), vals}
	}
	return nil
}

// tensorNames lists a file's tensors (sorted, for error messages).
func (f *tinyASRFile) tensorNames() []string {
	names := make([]string, 0, len(f.T))
	for k := range f.T {
		names = append(names, k)
	}
	sort.Strings(names)
	return names
}

func (f *tinyASRFile) has(k string) bool { _, ok := f.T[k]; return ok }

func (f *tinyASRFile) get(k string) ([]int, []float32, error) {
	t, ok := f.T[k]
	if !ok {
		return nil, nil, fmt.Errorf("tinyasr: tensor %s is missing", k)
	}
	return t.Dims, t.Data, nil
}

// vec is tensor k, which must hold exactly n values.
func (f *tinyASRFile) vec(k string, n int) ([]float32, error) {
	_, v, err := f.get(k)
	if err != nil {
		return nil, err
	}
	if len(v) != n {
		return nil, fmt.Errorf("tinyasr: tensor %s has %d values, want %d", k, len(v), n)
	}
	return v, nil
}

// c is setting k, which must lie in lo..hi.
func (f *tinyASRFile) c(k string, lo, hi int) (int, error) {
	v, ok := f.Cfg[k]
	if !ok {
		return 0, fmt.Errorf("tinyasr: setting %s is missing", k)
	}
	if v < lo || v > hi {
		return 0, fmt.Errorf("tinyasr: setting %s = %d out of range %d..%d", k, v, lo, hi)
	}
	return v, nil
}

// linear is k.weight (n x kk; n 0: any) with k.bias when bias is set.
func (f *tinyASRFile) linear(k string, bias bool, n, kk int) (taLinear, error) {
	b := ""
	if bias {
		b = k + ".bias"
	}
	return f.linearNamed(k+".weight", b, n, kk)
}

func (f *tinyASRFile) linearNamed(name, bias string, n, kk int) (taLinear, error) {
	d, v, err := f.get(name)
	if err != nil {
		return taLinear{}, err
	}
	if len(d) == 0 {
		return taLinear{}, fmt.Errorf("tinyasr: %s is a scalar", name)
	}
	rows := d[0]
	cols := len(v) / max(rows, 1)
	if rows == 0 || (n != 0 && n != rows) || cols != kk || rows*cols != len(v) {
		return taLinear{}, fmt.Errorf("tinyasr: %s has shape %v, want (%d, %d)", name, d, n, kk)
	}
	l := taLinear{W: v, N: rows, K: kk}
	if bias != "" {
		if l.B, err = f.vec(bias, rows); err != nil {
			return taLinear{}, err
		}
	}
	return l, nil
}

// TinyASRRepo is the release's Hub repo.
const TinyASRRepo = "TelegramMessenger/TinyASR"

// TinyASRDefaultPack is the pack a bare TinyASRRepo spec loads.
const TinyASRDefaultPack = "en-ru-uk"

// ResolveTinyASR maps a model spec to a TinyASR file or folder: a local
// .tzf / .tzf.gz file, a local float32 checkpoint folder, or on the Hub
// "TelegramMessenger/TinyASR[/<pack>]" (the pack's int4 runtime file
// models/<pack>.tzf.gz, ~30-38 MB) or
// "TelegramMessenger/TinyASR/checkpoints/float32/<pack>" (the float32
// checkpoint). ok is false when spec is none of these.
func ResolveTinyASR(spec string) (path string, ok bool, err error) {
	if st, e := os.Stat(spec); e == nil {
		if st.IsDir() {
			return spec, IsTinyASRFolder(spec), nil
		}
		return spec, strings.HasSuffix(spec, ".tzf") || strings.HasSuffix(spec, ".tzf.gz"), nil
	}
	rest, ok := tinyASRHubPath(spec)
	if !ok {
		return "", false, nil
	}
	if rest == "" {
		rest = TinyASRDefaultPack
	}
	if pack, isF32 := strings.CutPrefix(rest, "checkpoints/float32/"); isF32 {
		var dir string
		for _, name := range []string{"config.json", "tokens.json"} {
			p, err := hub.Download(TinyASRRepo, "main", "checkpoints/float32/"+pack+"/"+name)
			if err != nil {
				return "", true, err
			}
			dir = filepath.Dir(p)
		}
		if _, err := hub.Download(TinyASRRepo, "main", "checkpoints/float32/"+pack+"/model.safetensors"); err != nil {
			if _, err2 := hub.Download(TinyASRRepo, "main", "checkpoints/float32/"+pack+"/model.dequantized.safetensors"); err2 != nil {
				return "", true, err
			}
		}
		return dir, true, nil
	}
	p, err := hub.Download(TinyASRRepo, "main", "models/"+strings.TrimSuffix(rest, ".tzf.gz")+".tzf.gz")
	return p, true, err
}

// tinyASRHubPath is the part of a "TelegramMessenger/TinyASR[/...]" spec
// after the repo.
func tinyASRHubPath(spec string) (string, bool) {
	s := strings.Trim(filepath.ToSlash(spec), "/")
	if len(s) < len(TinyASRRepo) || !strings.EqualFold(s[:len(TinyASRRepo)], TinyASRRepo) || (len(s) > len(TinyASRRepo) && s[len(TinyASRRepo)] != '/') {
		return "", false
	}
	return strings.Trim(s[len(TinyASRRepo):], "/"), true
}

// IsTinyASRSpec reports, without downloading, whether ResolveTinyASR
// takes spec.
func IsTinyASRSpec(spec string) bool {
	if st, err := os.Stat(spec); err == nil {
		if st.IsDir() {
			return IsTinyASRFolder(spec)
		}
		return strings.HasSuffix(spec, ".tzf") || strings.HasSuffix(spec, ".tzf.gz")
	}
	_, ok := tinyASRHubPath(spec)
	return ok
}
