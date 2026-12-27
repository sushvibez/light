package video

import (
	"bytes"
	"fmt"
	"image"
	"io"
	"os/exec"
	"strconv"
	"strings"
)

// Info is what Probe reads of a video's first video stream.
type Info struct {
	Width, Height int
	FPS           float64 // average frame rate
	Frames        int     // frame count (counted by decoding when the header lacks it)
}

// Probe reads the size, average frame rate and frame count of path's first
// video stream with ffprobe (on PATH, beside ffmpeg).
func Probe(path string) (Info, error) {
	bin, err := exec.LookPath("ffprobe")
	if err != nil {
		return Info{}, fmt.Errorf("video: probing %s needs ffprobe on PATH: %w", path, err)
	}
	run := func(extra ...string) (map[string]string, error) {
		args := append([]string{"-v", "error", "-select_streams", "v:0"}, extra...)
		args = append(args, "-of", "default=noprint_wrappers=1", path)
		var out, stderr bytes.Buffer
		cmd := exec.Command(bin, args...)
		cmd.Stdout, cmd.Stderr = &out, &stderr
		if err := cmd.Run(); err != nil {
			return nil, fmt.Errorf("video: %s: %v: %s", path, err, stderr.String())
		}
		kv := map[string]string{}
		for _, line := range strings.Split(out.String(), "\n") {
			if k, v, ok := strings.Cut(strings.TrimSpace(line), "="); ok {
				kv[k] = v
			}
		}
		return kv, nil
	}
	kv, err := run("-show_entries", "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames")
	if err != nil {
		return Info{}, err
	}
	var in Info
	in.Width, _ = strconv.Atoi(kv["width"])
	in.Height, _ = strconv.Atoi(kv["height"])
	in.FPS = parseRate(kv["avg_frame_rate"])
	if in.FPS == 0 {
		in.FPS = parseRate(kv["r_frame_rate"])
	}
	if in.Frames, err = strconv.Atoi(kv["nb_frames"]); err != nil || in.Frames <= 0 {
		if kv, err = run("-count_frames", "-show_entries", "stream=nb_read_frames"); err != nil {
			return Info{}, err
		}
		in.Frames, _ = strconv.Atoi(kv["nb_read_frames"])
	}
	if in.Width <= 0 || in.Height <= 0 || in.Frames <= 0 {
		return Info{}, fmt.Errorf("video: %s: no video frames found", path)
	}
	return in, nil
}

// parseRate reads an ffprobe rate such as "30000/1001" (0 when unknown).
func parseRate(s string) float64 {
	n, d, ok := strings.Cut(s, "/")
	num, err := strconv.ParseFloat(n, 64)
	if err != nil {
		return 0
	}
	if !ok {
		return num
	}
	den, err := strconv.ParseFloat(d, 64)
	if err != nil || den == 0 {
		return 0
	}
	return num / den
}

// ReadFrameIndices decodes path with ffmpeg (on PATH) frame by frame at its
// own rate and size and keeps the frames at the given indices (ascending,
// repeats allowed), so only those are held in memory. w and h are the
// frame size (Probe's).
func ReadFrameIndices(path string, w, h int, indices []int) ([]image.Image, error) {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, fmt.Errorf("video: reading %s needs ffmpeg on PATH: %w", path, err)
	}
	for i := 1; i < len(indices); i++ {
		if indices[i] < indices[i-1] {
			return nil, fmt.Errorf("video: frame indices must ascend")
		}
	}
	if len(indices) == 0 {
		return nil, nil
	}
	var stderr bytes.Buffer
	cmd := exec.Command(bin, "-v", "error", "-i", path, "-an", "-fps_mode", "passthrough",
		"-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1")
	cmd.Stderr = &stderr
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	frames := make([]image.Image, 0, len(indices))
	buf := make([]byte, 3*w*h)
	next := 0
	for n := 0; next < len(indices); n++ {
		if _, err := io.ReadFull(out, buf); err != nil {
			break
		}
		if indices[next] != n {
			continue
		}
		f := image.NewRGBA(image.Rect(0, 0, w, h))
		for i := range w * h {
			f.Pix[4*i], f.Pix[4*i+1], f.Pix[4*i+2], f.Pix[4*i+3] = buf[3*i], buf[3*i+1], buf[3*i+2], 255
		}
		for next < len(indices) && indices[next] == n {
			frames = append(frames, f)
			next++
		}
	}
	// The frames past the last index are not needed: stop the decoder.
	out.Close()
	if cmd.Process != nil {
		cmd.Process.Kill()
	}
	cmd.Wait()
	if next < len(indices) {
		return nil, fmt.Errorf("video: %s: decoded fewer frames than frame %d: %s", path, indices[next], stderr.String())
	}
	return frames, nil
}
