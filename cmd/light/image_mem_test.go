package main

import (
	"bytes"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"light/device"
	"light/diffusion"
	"light/tensor"
)

// fakePipe is a residencyPipe whose host cache can be refused.
type fakePipe struct {
	res      diffusion.Residency
	cacheErr error
	sets     []diffusion.Residency
}

func (f *fakePipe) SetResidency(r diffusion.Residency) error {
	f.sets = append(f.sets, r)
	if r == diffusion.HostCached && f.cacheErr != nil {
		return f.cacheErr
	}
	f.res = r
	return nil
}
func (f *fakePipe) Residency() diffusion.Residency { return f.res }
func (f *fakePipe) HostCache() (int64, bool) {
	if f.res == diffusion.HostCached {
		return 16 << 30, true
	}
	return 0, false
}

var errFakeOOM = errors.New("cudart: cudaMalloc: out of memory (code 2)")

// An out-of-memory error loading both models resident falls back to the
// host-cached mode (CUDA) or to loading in turn, with one notice; explicit
// modes (no auto) return the error.
func TestLoadTwoModelFallback(t *testing.T) {
	for _, c := range []struct {
		name     string
		plan     memPlan
		cacheErr error
		wantRes  diffusion.Residency
		wantNote string
		wantErr  bool
	}{
		{"swap", memPlan{auto: true, swap: true}, nil, diffusion.HostCached, "switching to the host-cached swap mode (16.0 GB of text encoder + transformer weights in pinned host memory", false},
		{"ram-short", memPlan{auto: true, swap: true}, fmt.Errorf("%w: 16.0 GB of checkpoints, 9.0 GB available", diffusion.ErrHostMemory), diffusion.SequentialLoad,
			"loading them in turn for each prompt (host cache: not enough host memory", false},
		{"no-cuda", memPlan{auto: true}, nil, diffusion.SequentialLoad, "loading them in turn for each prompt", false},
		{"explicit", memPlan{}, nil, 0, "", true},
	} {
		t.Run(c.name, func(t *testing.T) {
			var msg bytes.Buffer
			c.plan.msg = &msg
			var loads []bool
			p, err := loadTwoModel(c.plan, func(inTurn bool) (*fakePipe, error) {
				loads = append(loads, inTurn)
				if !inTurn {
					return nil, errFakeOOM
				}
				return &fakePipe{res: diffusion.SequentialLoad, cacheErr: c.cacheErr}, nil
			})
			if c.wantErr {
				if err == nil || len(loads) != 1 {
					t.Fatalf("err %v after loads %v, want the OOM after one", err, loads)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if fmt.Sprint(loads) != "[false true]" {
				t.Errorf("loads %v, want resident then in turn", loads)
			}
			if p.res != c.wantRes {
				t.Errorf("residency %v, want %v", p.res, c.wantRes)
			}
			out := msg.String()
			if strings.Count(out, "\n") != 1 || !strings.Contains(out, c.wantNote) {
				t.Errorf("notice %q, want one line with %q", out, c.wantNote)
			}
		})
	}
	// -host-cache on a machine short of RAM: loads in turn, says why.
	var msg bytes.Buffer
	p, err := loadTwoModel(memPlan{start: diffusion.HostCached, msg: &msg}, func(inTurn bool) (*fakePipe, error) {
		return &fakePipe{res: diffusion.SequentialLoad, cacheErr: diffusion.ErrHostMemory}, nil
	})
	if err != nil || p.res != diffusion.SequentialLoad || !strings.Contains(msg.String(), "loading the text encoder and transformer in turn instead") {
		t.Errorf("-host-cache without RAM: %v, %v, %q", err, p.res, msg.String())
	}
}

// An out-of-memory error generating with both models resident degrades the
// session once (one notice) and retries the same image, which is written;
// later images run in the new mode without another notice.
func TestImageSessionOOMFallback(t *testing.T) {
	dir := t.TempDir()
	pix, err := tensor.New(make([]float32, 3*16*16), []int{1, 3, 16, 16}, device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	fp := &fakePipe{res: diffusion.Resident}
	var seeds []uint64
	var msg bytes.Buffer
	s := &imageSession{msg: &msg, base: filepath.Join(dir, "x.png"), req: imageReq{seed: 5},
		fallback: sessionFallback(fp, memPlan{auto: true, swap: true}),
		gen: func(r imageReq, _ stepFunc) (diffusion.Image, error) {
			seeds = append(seeds, r.seed)
			if fp.res == diffusion.Resident {
				return diffusion.Image{}, errFakeOOM
			}
			return diffusion.Image{Pixels: pix}, nil
		}}
	if err := s.run(strings.NewReader("a\nb\n"), false); err != nil {
		t.Fatal(err)
	}
	out := msg.String()
	if fmt.Sprint(seeds) != "[5 5 6]" {
		t.Errorf("generated seeds %v, want 5 (out of memory), 5 again, 6", seeds)
	}
	if strings.Count(out, "out of memory with the text encoder") != 1 || strings.Contains(out, "error:") {
		t.Errorf("want one notice and no error:\n%s", out)
	}
	for _, f := range []string{"x_001.png", "x_002.png"} {
		if _, err := os.Stat(filepath.Join(dir, f)); err != nil {
			t.Error(err)
		}
	}
	if fp.res != diffusion.HostCached {
		t.Errorf("residency %v after the fallback", fp.res)
	}
	// Explicit -keep-loaded: no fallback (sessionFallback is nil), the
	// error and hint are reported.
	if sessionFallback(&fakePipe{}, memPlan{}) != nil {
		t.Error("a fallback without auto")
	}
}
