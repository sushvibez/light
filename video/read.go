package video

import (
	"bytes"
	"fmt"
	"image"
	"image/png"
	"io"
	"os/exec"
	"strconv"
)

// ReadFrames decodes a video file with ffmpeg (on PATH) at fps frames a
// second (each output frame takes the source frame at or before its time,
// ffmpeg's fps=<fps>:round=up, as Vidu S3 reads its sources), at its own
// size, at most max frames (0: all). fps 0 keeps the source's frames.
func ReadFrames(path string, fps float64, max int) ([]image.Image, error) {
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, fmt.Errorf("video: reading %s needs ffmpeg on PATH: %w", path, err)
	}
	// The size, from the first frame as PNG.
	var first bytes.Buffer
	var stderr bytes.Buffer
	cmd := exec.Command(bin, "-v", "error", "-i", path, "-an", "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1")
	cmd.Stdout, cmd.Stderr = &first, &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("video: %s: %v: %s", path, err, stderr.String())
	}
	im, err := png.Decode(&first)
	if err != nil {
		return nil, fmt.Errorf("video: %s: first frame: %w", path, err)
	}
	w, h := im.Bounds().Dx(), im.Bounds().Dy()
	args := []string{"-v", "error", "-i", path, "-an"}
	if fps > 0 {
		args = append(args, "-vf", "fps="+strconv.FormatFloat(fps, 'f', -1, 64)+":round=up")
	}
	if max > 0 {
		args = append(args, "-frames:v", strconv.Itoa(max))
	}
	args = append(args, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1")
	stderr.Reset()
	cmd = exec.Command(bin, args...)
	cmd.Stderr = &stderr
	out, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	var frames []image.Image
	buf := make([]byte, 3*w*h)
	for {
		if _, err := io.ReadFull(out, buf); err != nil {
			if err == io.EOF {
				break
			}
			cmd.Wait()
			return nil, fmt.Errorf("video: %s: incomplete frame: %w", path, err)
		}
		f := image.NewRGBA(image.Rect(0, 0, w, h))
		for i := range w * h {
			f.Pix[4*i], f.Pix[4*i+1], f.Pix[4*i+2], f.Pix[4*i+3] = buf[3*i], buf[3*i+1], buf[3*i+2], 255
		}
		frames = append(frames, f)
	}
	if err := cmd.Wait(); err != nil {
		return nil, fmt.Errorf("video: %s: %v: %s", path, err, stderr.String())
	}
	if len(frames) == 0 {
		return nil, fmt.Errorf("video: %s has no frames", path)
	}
	return frames, nil
}
