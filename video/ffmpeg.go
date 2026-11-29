package video

import (
	"bytes"
	"fmt"
	"image"
	"io"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
)

// FFmpeg pipes raw RGB24 frames to an ffmpeg process that encodes them to
// path: H.264 (libx264, yuv420p, CRF 18, faststart) for .mp4 / .mkv / .mov,
// or ffmpeg's default codec for the container otherwise. Odd sizes are
// padded to even, as yuv420p needs. Frames are taken as opaque.
type FFmpeg struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	stderr bytes.Buffer
	width  int
	height int
	row    []byte
	done   bool
}

// HaveFFmpeg reports whether ffmpeg is on PATH.
func HaveFFmpeg() bool {
	_, err := exec.LookPath("ffmpeg")
	return err == nil
}

// NewFFmpeg starts ffmpeg writing w x h frames at fps to path (overwritten).
func NewFFmpeg(path string, w, h int, fps float64) (*FFmpeg, error) {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, fmt.Errorf("video: %s needs ffmpeg on PATH (or write .avi / .gif): %w", path, err)
	}
	args := []string{"-hide_banner", "-loglevel", "error", "-y",
		"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", fmt.Sprintf("%dx%d", w, h),
		"-r", strconv.FormatFloat(fps, 'f', -1, 64), "-i", "-",
		"-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"}
	switch strings.ToLower(filepath.Ext(path)) {
	case ".mp4", ".mkv", ".mov":
		args = append(args, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart")
	}
	f := &FFmpeg{width: w, height: h, row: make([]byte, 3*w)}
	f.cmd = exec.Command(bin, append(args, path)...)
	f.cmd.Stderr = &f.stderr
	if f.stdin, err = f.cmd.StdinPipe(); err != nil {
		return nil, err
	}
	if err := f.cmd.Start(); err != nil {
		return nil, err
	}
	return f, nil
}

// AddFrame sends img (w x h) to ffmpeg.
func (f *FFmpeg) AddFrame(img image.Image) error {
	if err := checkSize(img, f.width, f.height); err != nil {
		return err
	}
	b := img.Bounds()
	for y := range f.height {
		for x := range f.width {
			r, g, bl, _ := img.At(b.Min.X+x, b.Min.Y+y).RGBA()
			f.row[3*x], f.row[3*x+1], f.row[3*x+2] = byte(r>>8), byte(g>>8), byte(bl>>8)
		}
		if _, err := f.stdin.Write(f.row); err != nil {
			return fmt.Errorf("video: ffmpeg: %w: %s", err, f.stderr.String())
		}
	}
	return nil
}

// Close ends the input and waits for ffmpeg to finish the file.
func (f *FFmpeg) Close() error {
	if f.done {
		return fmt.Errorf("video: ffmpeg writer already closed")
	}
	f.done = true
	f.stdin.Close()
	if err := f.cmd.Wait(); err != nil {
		return fmt.Errorf("video: ffmpeg: %w: %s", err, f.stderr.String())
	}
	return nil
}
