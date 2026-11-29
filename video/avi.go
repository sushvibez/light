package video

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"image"
	"image/jpeg"
	"io"
	"math"
)

// AVI writes Motion-JPEG frames into a RIFF AVI 1.0 file (one video
// stream, an idx1 index; under 4 GB). Frames stream to the WriteSeeker; the
// header counts are patched on Close.
type AVI struct {
	w        io.WriteSeeker
	closer   io.Closer // the file Create opened, closed after the index
	width    int
	height   int
	fps      float64
	quality  int
	pos      int64    // bytes written so far
	sizes    []uint32 // frame chunk payload sizes
	maxFrame uint32
	buf      bytes.Buffer
	err      error
	done     bool
}

// Fixed offsets in the header written by NewAVI.
const (
	aviOffTotalFrames = 48
	aviOffAvihBuffer  = 60
	aviOffStrhLength  = 140
	aviOffStrhBuffer  = 144
	aviOffMaxBytes    = 36
	aviOffMoviSize    = 216
	aviHeaderLen      = 224 // up to and including the "movi" fourcc
)

// fpsRational is fps as dwRate / dwScale (exact for integers, to 1/1000
// otherwise).
func fpsRational(fps float64) (rate, scale uint32) {
	if fps == math.Trunc(fps) {
		return uint32(fps), 1
	}
	r, s := uint32(math.Round(fps*1000)), uint32(1000)
	a, b := r, s
	for b != 0 {
		a, b = b, a%b
	}
	return r / a, s / a
}

// NewAVI starts an MJPEG AVI of w x h frames at fps on ws; quality is the
// JPEG quality (1-100).
func NewAVI(ws io.WriteSeeker, w, h int, fps float64, quality int) (*AVI, error) {
	if w <= 0 || h <= 0 || fps <= 0 {
		return nil, fmt.Errorf("video: AVI needs a positive size and fps, got %dx%d at %v", w, h, fps)
	}
	a := &AVI{w: ws, width: w, height: h, fps: fps, quality: quality}
	rate, scale := fpsRational(fps)
	var hd bytes.Buffer
	le := func(vs ...any) {
		for _, v := range vs {
			binary.Write(&hd, binary.LittleEndian, v)
		}
	}
	le([]byte("RIFF"), uint32(0), []byte("AVI "))
	le([]byte("LIST"), uint32(192), []byte("hdrl"))
	le([]byte("avih"), uint32(56),
		uint32(math.Round(1e6/fps)), uint32(0), uint32(0), uint32(0x10), // µs a frame, max bytes/s, padding, AVIF_HASINDEX
		uint32(0), uint32(0), uint32(1), uint32(0), // total frames, initial frames, streams, suggested buffer
		uint32(w), uint32(h), [4]uint32{})
	le([]byte("LIST"), uint32(116), []byte("strl"))
	le([]byte("strh"), uint32(56), []byte("vids"), []byte("MJPG"),
		uint32(0), uint16(0), uint16(0), uint32(0), // flags, priority, language, initial frames
		scale, rate, uint32(0), uint32(0), uint32(0), // scale, rate, start, length, suggested buffer
		int32(-1), uint32(0), // quality (default), sample size (variable)
		[4]int16{0, 0, int16(w), int16(h)})
	le([]byte("strf"), uint32(40), uint32(40), int32(w), int32(h), uint16(1), uint16(24), []byte("MJPG"),
		uint32(w*h*3), int32(0), int32(0), uint32(0), uint32(0))
	le([]byte("LIST"), uint32(0), []byte("movi"))
	if hd.Len() != aviHeaderLen {
		return nil, fmt.Errorf("video: AVI header is %d bytes, want %d", hd.Len(), aviHeaderLen)
	}
	if _, err := ws.Write(hd.Bytes()); err != nil {
		return nil, err
	}
	a.pos = aviHeaderLen
	return a, nil
}

// AddFrame JPEG-encodes img (w x h) as the next frame.
func (a *AVI) AddFrame(img image.Image) error {
	if a.err != nil {
		return a.err
	}
	if err := checkSize(img, a.width, a.height); err != nil {
		return err
	}
	a.buf.Reset()
	a.buf.Write([]byte("00dc\x00\x00\x00\x00"))
	if err := jpeg.Encode(&a.buf, img, &jpeg.Options{Quality: a.quality}); err != nil {
		return err
	}
	n := uint32(a.buf.Len() - 8)
	binary.LittleEndian.PutUint32(a.buf.Bytes()[4:], n)
	if n%2 == 1 {
		a.buf.WriteByte(0)
	}
	if _, err := a.w.Write(a.buf.Bytes()); err != nil {
		a.err = err
		return err
	}
	a.pos += int64(a.buf.Len())
	a.sizes = append(a.sizes, n)
	a.maxFrame = max(a.maxFrame, n)
	return nil
}

// Close writes the index, patches the header and closes the file Create
// opened.
func (a *AVI) Close() error {
	if a.done {
		return fmt.Errorf("video: AVI already closed")
	}
	a.done = true
	err := a.finish()
	if a.closer != nil {
		if cerr := a.closer.Close(); err == nil {
			err = cerr
		}
	}
	return err
}

func (a *AVI) finish() error {
	if a.err != nil {
		return a.err
	}
	var idx bytes.Buffer
	idx.WriteString("idx1")
	binary.Write(&idx, binary.LittleEndian, uint32(16*len(a.sizes)))
	off := uint32(4) // from the "movi" fourcc
	for _, n := range a.sizes {
		idx.WriteString("00dc")
		binary.Write(&idx, binary.LittleEndian, [3]uint32{0x10, off, n}) // AVIIF_KEYFRAME
		off += 8 + n + n%2
	}
	if _, err := a.w.Write(idx.Bytes()); err != nil {
		return err
	}
	end := a.pos + int64(idx.Len())
	if end > math.MaxUint32 {
		return fmt.Errorf("video: AVI is %d bytes, over the 4 GB of AVI 1.0", end)
	}
	frames := uint32(len(a.sizes))
	for _, p := range []struct {
		off int64
		v   uint32
	}{
		{4, uint32(end - 8)},
		{aviOffMoviSize, uint32(a.pos - (aviOffMoviSize + 4))},
		{aviOffTotalFrames, frames},
		{aviOffStrhLength, frames},
		{aviOffAvihBuffer, a.maxFrame},
		{aviOffStrhBuffer, a.maxFrame},
		{aviOffMaxBytes, uint32(math.Min(float64(a.maxFrame)*a.fps, math.MaxUint32))},
	} {
		if _, err := a.w.Seek(p.off, io.SeekStart); err != nil {
			return err
		}
		if err := binary.Write(a.w, binary.LittleEndian, p.v); err != nil {
			return err
		}
	}
	_, err := a.w.Seek(end, io.SeekStart)
	return err
}
