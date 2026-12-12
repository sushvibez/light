package video

import (
	"bytes"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// MuxAudio writes out with the video stream of videoPath (copied) and the
// audio of audioPath (AAC 192 kb/s), cut to the shorter of the two, through
// ffmpeg.
func MuxAudio(videoPath, audioPath, out string) error {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return fmt.Errorf("video: muxing audio needs ffmpeg on PATH: %w", err)
	}
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return err
	}
	var stderr bytes.Buffer
	cmd := exec.Command(bin, "-hide_banner", "-loglevel", "error", "-y", "-i", videoPath, "-i", audioPath,
		"-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
		"-movflags", "+faststart", out)
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("video: ffmpeg mux: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return nil
}
