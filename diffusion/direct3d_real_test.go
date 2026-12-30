package diffusion

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"image"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/safetensors"
	"github.com/sushvibez/light/tensor"
)

// Direct3D-V3 against scripts/verify/ref_direct3d_real.py (the release's own
// functions on the real weights, F32 with TF32 off by default):
//
//	LIGHT_D3D_REF=<out> LIGHT_D3D_REPO=<model folder> LIGHT_D3D_DINOV3=<folder> \
//	  LIGHT_D3D_IMAGE=<image> LIGHT_D3D_COARSE=<mesh.obj> [LIGHT_D3D_MATTE=<BiRefNet folder>] \
//	  go test ./diffusion -run 'TestDirect3DReal' -v -timeout 90m
//
// TestDirect3DRealStages checks, per stage of the reference's run:
//   - BiRefNet's matte (with LIGHT_D3D_MATTE) against fg.png's alpha: mean
//     |diff| <= 1/255 (the release runs it under FP16 autocast)
//   - prepare_image from fg.png: within 1/255 + 1e-6
//   - the DINOv3 features at each stage's image size: relative RMS <= 1e-3
//   - mesh_patches of the coarse mesh (512) and of the reference's previous
//     stage mesh: the same patches (at most 0.01 % differing)
//   - the SparseDiT teacher-forced at the saved steps, with the image
//     condition and with zeros: relative RMS <= 1e-3
//   - sparse marching cubes on the reference's SDF: the same mesh (faces
//     identical, vertices within 1e-6), and the hole filling: the same faces
//
// TestDirect3DRealFreeRun samples each stage on the reference's patches,
// condition and noise and compares the SDF (relative RMS <= 2e-2: fifteen
// guided steps amplify F32 rounding) and the meshes (vertex and face counts
// within 1 %, Chamfer distance reported). Writes light.json.
type d3dReal struct {
	t     *testing.T
	dir   string
	repo  string
	dev   device.Device
	ref   map[string]any
	out   map[string]any
	stage []int
}

func newD3DReal(t *testing.T) *d3dReal {
	dir := os.Getenv("LIGHT_D3D_REF")
	if dir == "" {
		t.Skip("LIGHT_D3D_REF not set")
	}
	if !device.CUDAAvailable() {
		t.Skip("no CUDA")
	}
	dev, err := device.CUDA(0)
	if err != nil {
		t.Fatal(err)
	}
	r := &d3dReal{t: t, dir: dir, repo: os.Getenv("LIGHT_D3D_REPO"), dev: dev, out: map[string]any{}}
	raw, err := os.ReadFile(filepath.Join(dir, "ref.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &r.ref); err != nil {
		t.Fatal(err)
	}
	for k := range r.ref["stages"].(map[string]any) {
		s, _ := strconv.Atoi(k)
		r.stage = append(r.stage, s)
	}
	sort.Ints(r.stage)
	if old, err := os.ReadFile(filepath.Join(dir, "light.json")); err == nil {
		json.Unmarshal(old, &r.out)
	}
	return r
}

func (r *d3dReal) save() {
	b, _ := json.MarshalIndent(r.out, "", " ")
	os.WriteFile(filepath.Join(r.dir, "light.json"), b, 0o644)
}

func (r *d3dReal) f32(name string) []float32 {
	b, err := os.ReadFile(filepath.Join(r.dir, name))
	if err != nil {
		r.t.Fatal(err)
	}
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func (r *d3dReal) i32(name string) []int32 {
	b, err := os.ReadFile(filepath.Join(r.dir, name))
	if err != nil {
		r.t.Fatal(err)
	}
	v := make([]int32, len(b)/4)
	for i := range v {
		v[i] = int32(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func (r *d3dReal) coords(s int) [][3]int32 {
	c := r.i32(fmt.Sprintf("s%d_coords.i32", s))
	out := make([][3]int32, len(c)/3)
	for i := range out {
		out[i] = [3]int32{c[3*i], c[3*i+1], c[3*i+2]}
	}
	return out
}

func (r *d3dReal) mesh(v, f string) *mesh.Mesh {
	return &mesh.Mesh{Vertices: r.f32(v), Faces: r.i32(f)}
}

func (r *d3dReal) config(s int) *models.Direct3DConfig {
	c, err := models.LoadDirect3DConfig(filepath.Join(r.repo, fmt.Sprintf("shape_transformers_%d", s)))
	if err != nil {
		r.t.Fatal(err)
	}
	return c
}

func (r *d3dReal) cond(size int) *tensor.Tensor {
	v := r.f32(fmt.Sprintf("cond_%d.f32", size))
	D := 5120
	t, err := tensor.New(v, []int{1, len(v) / D, D}, r.dev)
	if err != nil {
		r.t.Fatal(err)
	}
	return t
}

// d3dRelRMS is ‖got − want‖ / ‖want‖ and the largest |got − want|.
func d3dRelRMS(got, want []float32) (float64, float64) {
	var d2, w2, mx float64
	for i := range want {
		d := float64(got[i]) - float64(want[i])
		d2 += d * d
		w2 += float64(want[i]) * float64(want[i])
		mx = math.Max(mx, math.Abs(d))
	}
	return math.Sqrt(d2 / math.Max(w2, 1e-30)), mx
}

func (r *d3dReal) host(x *tensor.Tensor) []float32 {
	h, err := x.To(device.CPU())
	if err != nil {
		r.t.Fatal(err)
	}
	if h, err = h.Contiguous(); err != nil {
		r.t.Fatal(err)
	}
	return append([]float32(nil), tensor.MustSlice[float32](h)...)
}

func d3dSamePatches(got, want [][3]int32) int {
	set := map[[3]int32]bool{}
	for _, c := range want {
		set[c] = true
	}
	diff := 0
	for _, c := range got {
		if !set[c] {
			diff++
		} else {
			delete(set, c)
		}
	}
	return diff + len(set)
}

func TestDirect3DRealStages(t *testing.T) {
	r := newD3DReal(t)
	defer r.save()
	// Matte and pixels.
	fgf, err := os.Open(filepath.Join(r.dir, "fg.png"))
	if err != nil {
		t.Fatal(err)
	}
	fgi, err := png.Decode(fgf)
	fgf.Close()
	if err != nil {
		t.Fatal(err)
	}
	fg := image.NewNRGBA(fgi.Bounds())
	for y := fgi.Bounds().Min.Y; y < fgi.Bounds().Max.Y; y++ {
		for x := fgi.Bounds().Min.X; x < fgi.Bounds().Max.X; x++ {
			fg.Set(x, y, fgi.At(x, y))
		}
	}
	p, err := LoadDirect3DPipeline(r.repo, r.dev, Direct3DLoadOptions{DINOv3: os.Getenv("LIGHT_D3D_DINOV3"), Matte: os.Getenv("LIGHT_D3D_MATTE"), MaxStage: r.stage[len(r.stage)-1]})
	if err != nil {
		t.Fatal(err)
	}
	if p.BiRefNet != nil && os.Getenv("LIGHT_D3D_IMAGE") != "" {
		f, err := os.Open(os.Getenv("LIGHT_D3D_IMAGE"))
		if err != nil {
			t.Fatal(err)
		}
		img, _, err := image.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		t0 := time.Now()
		cut, err := p.Foreground(img)
		if err != nil {
			t.Fatal(err)
		}
		var sum, mx float64
		n := 0
		for i := 3; i < len(cut.Pix); i += 4 {
			d := math.Abs(float64(cut.Pix[i]) - float64(fg.Pix[i]))
			sum += d
			mx = math.Max(mx, d)
			n++
		}
		t.Logf("matte: mean |diff| %.3f / 255, max %.0f (%.1f s)", sum/float64(n), mx, time.Since(t0).Seconds())
		r.out["matte_mean"], r.out["matte_max"] = sum/float64(n), mx
		if sum/float64(n) > 1 {
			t.Errorf("matte differs by %.3f / 255 on average", sum/float64(n))
		}
	}
	px := Direct3DPixels(fg)
	_, mx := d3dRelRMS(px, r.f32("pixels.f32"))
	t.Logf("pixels: max diff %.3g", mx)
	r.out["pixels_max"] = mx
	if mx > 1.0/255+1e-6 {
		t.Errorf("pixels differ by %.3g", mx)
	}
	refPx := r.f32("pixels.f32")
	sizes := map[int]bool{}
	for _, s := range r.stage {
		sizes[r.config(s).ImageSize] = true
	}
	for size := range sizes {
		t0 := time.Now()
		c, err := p.Condition(refPx, size)
		if err != nil {
			t.Fatal(err)
		}
		rel, mx := d3dRelRMS(r.host(c), r.f32(fmt.Sprintf("cond_%d.f32", size)))
		t.Logf("DINOv3 features at %d: relative RMS %.3g, max diff %.3g (%.1f s)", size, rel, mx, time.Since(t0).Seconds())
		r.out[fmt.Sprintf("cond_%d_rel", size)] = rel
		if rel > 1e-3 {
			t.Errorf("features at %d: relative RMS %.3g", size, rel)
		}
	}
	p.DINO = nil
	releaseMemory()
	// Patches, teacher-forced SparseDiT, marching cubes and hole filling.
	coarse, err := mesh.Read(os.Getenv("LIGHT_D3D_COARSE"))
	if err != nil {
		t.Fatal(err)
	}
	prev := coarse
	maxTok := int(r.ref["max_tokens"].(float64))
	for _, s := range r.stage {
		cfg := r.config(s)
		want := r.coords(s)
		t0 := time.Now()
		got, err := Direct3DMeshPatches(prev, s, cfg.Denoiser.PatchSize, maxTok)
		if err != nil {
			t.Fatal(err)
		}
		d := d3dSamePatches(got, want)
		t.Logf("stage %d: %d patches (reference %d), %d differ (%.1f s)", s, len(got), len(want), d, time.Since(t0).Seconds())
		r.out[fmt.Sprintf("s%d_patches", s)] = []int{len(got), len(want), d}
		if float64(d) > 1e-4*float64(len(want)) {
			t.Errorf("stage %d: %d of %d patches differ", s, d, len(want))
		}
		dit, err := p.LoadStage(s)
		if err != nil {
			t.Fatal(err)
		}
		g, err := dit.NewGrid(want)
		if err != nil {
			t.Fatal(err)
		}
		cond := r.cond(cfg.ImageSize)
		cc, err := dit.Context(cond)
		if err != nil {
			t.Fatal(err)
		}
		zero, _ := tensor.Zeros(cond.DType(), cond.Shape().Dims(), r.dev)
		uc, err := dit.Context(zero)
		if err != nil {
			t.Fatal(err)
		}
		for k := range cfg.Sampling.Steps {
			path := filepath.Join(r.dir, fmt.Sprintf("s%d_step%d.safetensors", s, k))
			if _, err := os.Stat(path); err != nil {
				continue
			}
			ref, _, err := safetensors.LoadFiles([]string{path}, device.CPU())
			if err != nil {
				t.Fatal(err)
			}
			x, err := ref["x"].To(r.dev)
			if err != nil {
				t.Fatal(err)
			}
			tt := tensor.MustSlice[float32](ref["t"])[0]
			for _, w := range []struct {
				name string
				ctx  *models.Direct3DContext
			}{{"cond_out", cc}, {"uncond_out", uc}} {
				if ref[w.name] == nil {
					continue
				}
				t0 := time.Now()
				y, err := dit.Forward(g, x, tt, w.ctx)
				if err != nil {
					t.Fatal(err)
				}
				rel, mx := d3dRelRMS(r.host(y), tensor.MustSlice[float32](ref[w.name]))
				t.Logf("stage %d step %d %s: relative RMS %.3g, max diff %.3g (%.1f s)", s, k, w.name, rel, mx, time.Since(t0).Seconds())
				r.out[fmt.Sprintf("s%d_step%d_%s", s, k, w.name)] = rel
				if rel > 1e-3 {
					t.Errorf("stage %d step %d %s: relative RMS %.3g", s, k, w.name, rel)
				}
			}
		}
		dit = nil
		releaseMemory()
		t0 = time.Now()
		mc, err := mesh.SparseMarchingCubes(r.f32(fmt.Sprintf("s%d_sdf.f32", s)), want, s, cfg.Denoiser.PatchSize, float32(cfg.MCThreshold))
		if err != nil {
			t.Fatal(err)
		}
		mcT := time.Since(t0)
		wmc := r.mesh(fmt.Sprintf("s%d_mc_v.f32", s), fmt.Sprintf("s%d_mc_f.i32", s))
		sameF, vmax := d3dSameMesh(mc, wmc)
		t.Logf("stage %d marching cubes: %d / %d vertices / faces (reference %d / %d), faces identical %v, vertices max diff %.3g (%.1f s)",
			s, mc.NumVertices(), mc.NumFaces(), wmc.NumVertices(), wmc.NumFaces(), sameF, vmax, mcT.Seconds())
		if !sameF || vmax > 1e-6 {
			t.Errorf("stage %d: marching cubes differ", s)
		}
		t0 = time.Now()
		filled, loops := mesh.FillHoleLoops(wmc, 0.30)
		wf := r.mesh(fmt.Sprintf("s%d_v.f32", s), fmt.Sprintf("s%d_f.i32", s))
		sameF, _ = d3dSameMesh(filled, wf)
		t.Logf("stage %d hole filling: %d loops, %d faces (reference %d), identical %v (%.1f s)", s, loops, filled.NumFaces(), wf.NumFaces(), sameF, time.Since(t0).Seconds())
		r.out[fmt.Sprintf("s%d_mc", s)] = []int{mc.NumVertices(), mc.NumFaces(), wmc.NumVertices(), wmc.NumFaces()}
		r.out[fmt.Sprintf("s%d_fill", s)] = []int{loops, filled.NumFaces(), wf.NumFaces()}
		if !sameF {
			t.Errorf("stage %d: hole filling differs", s)
		}
		prev = wf
	}
}

// d3dSameMesh reports whether the faces are identical and the largest vertex
// difference (Inf when the counts differ).
func d3dSameMesh(a, b *mesh.Mesh) (bool, float64) {
	same := len(a.Faces) == len(b.Faces)
	if same {
		for i := range a.Faces {
			if a.Faces[i] != b.Faces[i] {
				same = false
				break
			}
		}
	}
	if len(a.Vertices) != len(b.Vertices) {
		return same, math.Inf(1)
	}
	mx := 0.0
	for i := range a.Vertices {
		mx = math.Max(mx, math.Abs(float64(a.Vertices[i]-b.Vertices[i])))
	}
	return same, mx
}

// d3dChamfer is the symmetric mean nearest-vertex distance between the
// vertex sets (each subsampled to at most 200k points), in the meshes' units.
func d3dChamfer(a, b *mesh.Mesh) float64 {
	pts := func(m *mesh.Mesh) [][3]float32 {
		n := m.NumVertices()
		step := max(1, n/200000)
		var out [][3]float32
		for i := 0; i < n; i += step {
			out = append(out, [3]float32{m.Vertices[3*i], m.Vertices[3*i+1], m.Vertices[3*i+2]})
		}
		return out
	}
	pa, pb := pts(a), pts(b)
	const cell = 0.004
	type key [3]int32
	k := func(p [3]float32) key {
		return key{int32(math.Floor(float64(p[0]) / cell)), int32(math.Floor(float64(p[1]) / cell)), int32(math.Floor(float64(p[2]) / cell))}
	}
	one := func(src, dst [][3]float32) float64 {
		grid := map[key][]int{}
		for i, p := range dst {
			grid[k(p)] = append(grid[k(p)], i)
		}
		sum := 0.0
		for _, p := range src {
			c := k(p)
			best := math.Inf(1)
			for r := int32(1); ; r *= 2 {
				for x := c[0] - r; x <= c[0]+r; x++ {
					for y := c[1] - r; y <= c[1]+r; y++ {
						for z := c[2] - r; z <= c[2]+r; z++ {
							for _, j := range grid[key{x, y, z}] {
								q := dst[j]
								d := math.Sqrt(float64((p[0]-q[0])*(p[0]-q[0]) + (p[1]-q[1])*(p[1]-q[1]) + (p[2]-q[2])*(p[2]-q[2])))
								best = math.Min(best, d)
							}
						}
					}
				}
				if best <= float64(r)*cell || r >= 64 {
					break
				}
			}
			sum += best
		}
		return sum / float64(len(src))
	}
	return (one(pa, pb) + one(pb, pa)) / 2
}

// d3dNoise reads draw i of stage s's recorded noise (N · patch³ values).
func (r *d3dReal) noise(s, N, P3 int) func(i int) ([]float32, error) {
	path := filepath.Join(r.dir, fmt.Sprintf("s%d_noise.f32", s))
	return func(i int) ([]float32, error) {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		b := make([]byte, 4*N*P3)
		if _, err := f.ReadAt(b, int64(i)*int64(len(b))); err != nil {
			return nil, err
		}
		v := make([]float32, N*P3)
		for j := range v {
			v[j] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*j:]))
		}
		return v, nil
	}
}

func TestDirect3DRealFreeRun(t *testing.T) {
	r := newD3DReal(t)
	defer r.save()
	only := os.Getenv("LIGHT_D3D_STAGES") // e.g. "512": free-run only these stages
	for _, s := range r.stage {
		if only != "" && !strings.Contains(","+only+",", ","+strconv.Itoa(s)+",") {
			continue
		}
		cfg := r.config(s)
		P := cfg.Denoiser.PatchSize
		coords := r.coords(s)
		dit, _, err := models.LoadDirect3DDiT(filepath.Join(r.repo, fmt.Sprintf("shape_transformers_%d", s)), r.dev)
		if err != nil {
			t.Fatal(err)
		}
		var peak uint64
		stop := make(chan bool)
		go func() {
			for {
				select {
				case <-stop:
					return
				case <-time.After(200 * time.Millisecond):
					if free, total, err := device.CUDAMemInfo(0); err == nil {
						peak = max(peak, total-free)
					}
				}
			}
		}()
		t0 := time.Now()
		g, err := dit.NewGrid(coords)
		if err != nil {
			t.Fatal(err)
		}
		cond := r.cond(cfg.ImageSize)
		cc, err := dit.Context(cond)
		if err != nil {
			t.Fatal(err)
		}
		zero, _ := tensor.Zeros(cond.DType(), cond.Shape().Dims(), r.dev)
		uc, err := dit.Context(zero)
		if err != nil {
			t.Fatal(err)
		}
		x, err := models.Direct3DSample(dit, g, cc, uc, r.noise(s, len(coords), P*P*P), cfg.SamplingOptions(), nil)
		if err != nil {
			t.Fatal(err)
		}
		sdf := r.host(x)
		el := time.Since(t0)
		close(stop)
		rel, mx := d3dRelRMS(sdf, r.f32(fmt.Sprintf("s%d_sdf.f32", s)))
		st := r.ref["stages"].(map[string]any)[strconv.Itoa(s)].(map[string]any)
		t.Logf("stage %d free run (%d tokens): SDF relative RMS %.3g, max diff %.3g; %.1f s (reference %.1f s), device memory peak %.1f GB (reference allocator peak %.1f GB)",
			s, len(coords), rel, mx, el.Seconds(), st["sample_s"].(float64), float64(peak)/(1<<30), st["sample_peak_gb"].(float64))
		r.out[fmt.Sprintf("s%d_free_sdf_rel", s)] = rel
		r.out[fmt.Sprintf("s%d_free_s", s)] = el.Seconds()
		r.out[fmt.Sprintf("s%d_free_peak_gb", s)] = float64(peak) / (1 << 30)
		if rel > 2e-2 {
			t.Errorf("stage %d: free-run SDF relative RMS %.3g", s, rel)
		}
		dit, x = nil, nil
		releaseMemory()
		m, err := mesh.SparseMarchingCubes(sdf, coords, s, P, float32(cfg.MCThreshold))
		if err != nil {
			t.Fatal(err)
		}
		m, _ = mesh.FillHoleLoops(m, 0.30)
		w := r.mesh(fmt.Sprintf("s%d_v.f32", s), fmt.Sprintf("s%d_f.i32", s))
		ch := d3dChamfer(m, w)
		dv := math.Abs(float64(m.NumVertices()-w.NumVertices())) / float64(w.NumVertices())
		df := math.Abs(float64(m.NumFaces()-w.NumFaces())) / float64(w.NumFaces())
		t.Logf("stage %d mesh: %d vertices / %d faces (reference %d / %d), Chamfer %.3g (voxel %.3g)",
			s, m.NumVertices(), m.NumFaces(), w.NumVertices(), w.NumFaces(), ch, 1/float64(s-1))
		r.out[fmt.Sprintf("s%d_free_mesh", s)] = []float64{float64(m.NumVertices()), float64(m.NumFaces()), ch}
		if dv > 0.01 || df > 0.01 {
			t.Errorf("stage %d: mesh counts differ by %.2f %% / %.2f %%", s, 100*dv, 100*df)
		}
		if s == r.stage[len(r.stage)-1] || only != "" {
			if err := mesh.WriteGLB(filepath.Join(r.dir, fmt.Sprintf("light_free_%d.glb", s)), m); err != nil {
				t.Error(err)
			}
		}
	}
}
