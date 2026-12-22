package cli

import (
	"bytes"
	"errors"
	"fmt"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/sushvibez/light/audio"
	"github.com/sushvibez/light/diffusion"
	"github.com/sushvibez/light/engine"
	"github.com/sushvibez/light/tensor"
	"github.com/sushvibez/light/video"
)

// cmdVideoViduS3Avatar is `light video -image -audio` for Vidu S3 Avatar
// Mini: a talking video of the portrait, with the voice muxed in.
func cmdVideoViduS3Avatar(f *viduS3Flags, repo, prompt string) error {
	if *f.img == "" || *f.src != "" {
		return errors.New("vidu s3 avatar: give the portrait as -image (not -video)")
	}
	if len(f.refs) > 0 {
		return errors.New("vidu s3 avatar: -ref is an Editing input")
	}
	fmt.Fprintln(os.Stderr, viduS3License)
	d, err := engine.PickDevice(*f.dev)
	if err != nil {
		return err
	}
	lo := diffusion.ViduS3AvatarLoadOptions{Storage16: *f.bf16, Quantized: *f.quantized, WanVAE: *f.wanVAE,
		KeepLoaded: *f.keepLoaded, TextEncoder: *f.textEncoder, Wav2Vec: *f.wav2vec}
	if *f.encDev != "" {
		if lo.EncoderDevice, err = engine.PickDevice(*f.encDev); err != nil {
			return err
		}
	}
	chans, rate, err := readVoice(*f.voice)
	if err != nil {
		return err
	}
	stereo, err := diffusion.ViduS3AvatarLoadAudio(chans, rate)
	if err != nil {
		return err
	}
	dur := diffusion.ViduS3AvatarDuration(len(stereo[0]))
	if *f.duration > 0 {
		dur = math.Ceil(*f.duration*2) / 2
	}
	im, err := engine.LoadImageUpright(*f.img)
	if err != nil {
		return err
	}
	b := im.Bounds()
	h, w := diffusion.ViduS3AvatarSize(*f.resolution, b.Dx(), b.Dy())
	por, err := diffusion.ViduS3AvatarPixels(im, w, h)
	if err != nil {
		return err
	}
	hr, err := diffusion.ViduS3AvatarPixels(im, 2*w, 2*h)
	if err != nil {
		return err
	}

	start := time.Now()
	p, err := diffusion.LoadViduS3Avatar(repo, d, lo)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %.1f s\n", repo, time.Since(start).Seconds())
	gen := time.Now()
	hidden, err := p.EncodePrompt(prompt)
	if err != nil {
		return err
	}
	frames := 1 + int(math.Round(dur*diffusion.ViduS3FPS))
	fmt.Fprintf(os.Stderr, "prompt: %d tokens; %.1f s of audio -> %d frames at %dx%d\n",
		hidden.Dim(1), dur, frames, 2*w, 2*h)
	v, err := p.Animate(diffusion.ViduS3AvatarOptions{Portrait: por, PortraitHR: hr, Audio: stereo, Duration: dur,
		Prompt: hidden, Seed: *f.seed,
		Progress: func(stage string, i, n int) { fmt.Fprintf(os.Stderr, "%s %d/%d\n", stage, i+1, n) }})
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "made in %.1f s\n", time.Since(gen).Seconds())
	return writeViduS3Avatar(*f.out, v, diffusion.ViduS3AvatarSoundtrack(stereo, v.Dim(2)))
}

// readVoice reads a WAV, or another audio file decoded by ffmpeg, as
// channels at its own rate.
func readVoice(path string) ([][]float32, int, error) {
	if strings.EqualFold(filepath.Ext(path), ".wav") {
		return audio.ReadWAVChannels(path)
	}
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, 0, fmt.Errorf("%s: only .wav is read without ffmpeg on PATH", path)
	}
	tmp, err := os.MkdirTemp("", "light-voice")
	if err != nil {
		return nil, 0, err
	}
	defer os.RemoveAll(tmp)
	wav := filepath.Join(tmp, "voice.wav")
	var stderr bytes.Buffer
	cmd := exec.Command(bin, "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-vn", "-c:a", "pcm_s16le", wav)
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return nil, 0, fmt.Errorf("%s: ffmpeg: %w: %s", path, err, strings.TrimSpace(stderr.String()))
	}
	return audio.ReadWAVChannels(wav)
}

// writeViduS3Avatar writes the clip; .mp4 / .mkv / .mov carry the voice
// (muxed with ffmpeg), other formats get it as <name>.wav beside them.
func writeViduS3Avatar(path string, v *tensor.Tensor, track [][]float32) error {
	ext := strings.ToLower(filepath.Ext(path))
	container := ext == ".mp4" || ext == ".mkv" || ext == ".mov"
	mux := container && video.HaveFFmpeg()
	if container && !mux {
		path = strings.TrimSuffix(path, filepath.Ext(path)) + ".avi"
		fmt.Fprintf(os.Stderr, "ffmpeg not found: writing %s and a .wav instead\n", path)
	}
	wavPath := strings.TrimSuffix(path, filepath.Ext(path)) + ".wav"
	vidPath := path
	if mux {
		tmp, err := os.MkdirTemp("", "light-vidu-avatar")
		if err != nil {
			return err
		}
		defer os.RemoveAll(tmp)
		wavPath, vidPath = filepath.Join(tmp, "voice.wav"), filepath.Join(tmp, "video"+ext)
	}
	if err := diffusion.SaveViduS3Video(vidPath, v); err != nil {
		return err
	}
	wf, err := os.Create(wavPath)
	if err != nil {
		return err
	}
	if err := audio.WriteWAV16Channels(wf, track, diffusion.ViduS3AvatarSampleRate); err != nil {
		wf.Close()
		return err
	}
	if err := wf.Close(); err != nil {
		return err
	}
	if mux {
		if err := video.MuxAudio(vidPath, wavPath, path); err != nil {
			return err
		}
		fmt.Fprintf(os.Stderr, "wrote %s\n", path)
		return nil
	}
	fmt.Fprintf(os.Stderr, "wrote %s and %s\n", path, wavPath)
	return nil
}
