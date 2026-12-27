package video

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os/exec"
	"strings"
)

// HasAudio reports whether path has an audio stream (ffprobe on PATH).
func HasAudio(path string) (bool, error) {
	bin, err := exec.LookPath("ffprobe")
	if err != nil {
		return false, fmt.Errorf("video: probing %s needs ffprobe on PATH: %w", path, err)
	}
	var out, stderr bytes.Buffer
	cmd := exec.Command(bin, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "csv=p=0", path)
	cmd.Stdout, cmd.Stderr = &out, &stderr
	if err := cmd.Run(); err != nil {
		return false, fmt.Errorf("video: %s: %v: %s", path, err, stderr.String())
	}
	return strings.TrimSpace(out.String()) != "", nil
}

// ReadAudio decodes the first audio stream of path with ffmpeg (on PATH),
// mixed down to mono at rate Hz, as float32 samples in [-1, 1].
func ReadAudio(path string, rate int) ([]float32, error) {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, fmt.Errorf("video: reading the sound of %s needs ffmpeg on PATH: %w", path, err)
	}
	var out, stderr bytes.Buffer
	cmd := exec.Command(bin, "-v", "error", "-i", path, "-map", "0:a:0", "-vn", "-ac", "1", "-ar", fmt.Sprint(rate),
		"-f", "f32le", "pipe:1")
	cmd.Stdout, cmd.Stderr = &out, &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("video: %s: ffmpeg: %v: %s", path, err, strings.TrimSpace(stderr.String()))
	}
	b := out.Bytes()
	s := make([]float32, len(b)/4)
	for i := range s {
		s[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return s, nil
}
