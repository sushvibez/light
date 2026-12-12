// Package video writes frames (RGB images) to video files in pure Go:
// Motion-JPEG AVI (image/jpeg in a RIFF AVI 1.0 container; plays in VLC,
// ffmpeg / ffplay, mpv and Windows' players, not in browsers) and animated
// GIF (image/gif, 256 colours a frame). With ffmpeg on PATH it also pipes
// raw frames to ffmpeg for H.264 MP4 (or any container ffmpeg knows), the
// format browsers play.
package video

import (
	"fmt"
	"image"
	"os"
	"path/filepath"
	"strings"
)

// Writer takes frames of one size, in order, and finishes the file on Close.
type Writer interface {
	AddFrame(img image.Image) error
	Close() error
}

// Create opens path for frames of w x h at fps, choosing the format from
// the extension: .avi (MJPEG, quality 90), .gif, or anything else through
// ffmpeg (.mp4, .mkv, .webm, .mov; an error when ffmpeg is not on PATH).
func Create(path string, w, h int, fps float64) (Writer, error) {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return nil, err
	}
	switch ext := strings.ToLower(filepath.Ext(path)); ext {
	case ".avi":
		f, err := os.Create(path)
		if err != nil {
			return nil, err
		}
		a, err := NewAVI(f, w, h, fps, 90)
		if err != nil {
			f.Close()
			return nil, err
		}
		a.closer = f
		return a, nil
	case ".gif":
		f, err := os.Create(path)
		if err != nil {
			return nil, err
		}
		g := NewGIF(f, fps)
		g.closer = f
		return g, nil
	case "":
		return nil, fmt.Errorf("video: %q has no extension (.avi, .gif, .mp4, ...)", path)
	default:
		return NewFFmpeg(path, w, h, fps)
	}
}

// Save writes frames to path at fps (see Create for the formats).
func Save(path string, frames []image.Image, fps float64) error {
	if len(frames) == 0 {
		return fmt.Errorf("video: no frames")
	}
	b := frames[0].Bounds()
	vw, err := Create(path, b.Dx(), b.Dy(), fps)
	if err != nil {
		return err
	}
	for i, f := range frames {
		if err := vw.AddFrame(f); err != nil {
			vw.Close()
			return fmt.Errorf("video: frame %d: %w", i, err)
		}
	}
	return vw.Close()
}

func checkSize(img image.Image, w, h int) error {
	if b := img.Bounds(); b.Dx() != w || b.Dy() != h {
		return fmt.Errorf("video: frame is %dx%d, want %dx%d", b.Dx(), b.Dy(), w, h)
	}
	return nil
}
