package diffusion

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"github.com/sushvibez/light/internal/testfix"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/mesh"
	"github.com/sushvibez/light/models"
	"github.com/sushvibez/light/tensor"
)

var anigenTiny = testfix.Path("../models/testdata/anigen-tiny")

// AniGen's preprocess_image with the tiny DSINE on an RGBA object against
// AniGen's own (scripts/verify/ref_anigen_dsine.py with the AniGen
// checkout): the 518 x 518 RGB and normal-map images; Lanczos rounding
// differs slightly from Pillow's.
func TestAniGenPreprocessMatchesReference(t *testing.T) {
	testfix.Need(t)
	ds, err := models.LoadDSINE(testfix.Path("../models/testdata/anigen-dsine/dsine.pt"), device.CPU())
	if err != nil {
		t.Fatal(err)
	}
	p := &AniGenPipeline{DSINE: ds, Dev: device.CPU()}
	const S = 518
	rgb, nrm, _, _, err := p.preprocess(trellisReadPNG(t, trellisTiny+"/object.png"), S)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name string
		px   []float32
	}{{"rgb", rgb}, {"normal", nrm}} {
		want := trellisReadPNG(t, testfix.Path("../models/testdata/anigen-preprocess-"+c.name+".png"))
		var sum, mx float64
		far := 0
		for y := range S {
			for x := range S {
				r, g, b, _ := want.At(x, y).RGBA()
				for k, v := range []uint32{r, g, b} {
					d := math.Abs(float64(c.px[k*S*S+y*S+x]) - float64(v>>8)/255)
					sum += d
					mx = math.Max(mx, d)
					if d > 2.5/255 {
						far++
					}
				}
			}
		}
		mean := sum / float64(3*S*S)
		t.Logf("%s: mean |diff| %.5f, max %.4f; %d of %d values off by more than 2/255", c.name, mean, mx, far, 3*S*S)
		if mean > 0.002 || mx > 0.15 || far > 3*S*S/100 {
			t.Errorf("%s differs: mean %.5f, max %.4f", c.name, mean, mx)
		}
	}
}

// The whole AniGen chain after preprocessing on the tiny checkpoints
// (stage 1 solo flow + SS decoder, the SLat flow with joint conditioning,
// the SLat decoder) from random image tokens: a mesh, a rig whose weights
// rows sum to 1, and a skinned GLB that parses back with matching
// accessor counts.
func TestAniGenPipelineTinyChain(t *testing.T) {
	testfix.Need(t)
	dev := device.CPU()
	p := &AniGenPipeline{Dev: dev}
	var err error
	if p.SSFlow, err = models.LoadAniGenSSFlow(anigenTiny+"/ss_flow_solo", dev); err != nil {
		t.Fatal(err)
	}
	if p.SSDec, err = models.LoadAniGenSSDecoder(anigenTiny+"/ss_dae", dev); err != nil {
		t.Fatal(err)
	}
	if p.SLatFlow, err = models.LoadAniGenSLatFlow(anigenTiny+"/slat_flow", dev); err != nil {
		t.Fatal(err)
	}
	if p.SLatDec, err = models.LoadAniGenSLatDecoder(anigenTiny+"/slat_dae", dev); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	cond := func() *tensor.Tensor {
		v := make([]float32, 5*24)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		x, err := tensor.New(v, []int{1, 5, 24}, dev)
		if err != nil {
			t.Fatal(err)
		}
		return x
	}
	var r *AniGenResult
	for seed := range uint64(8) { // a random tiny model can decode an empty structure or mesh
		if r, err = p.FromConditions(cond(), cond(), AniGenOptions{Seed: seed, SSSteps: 2, SLatSteps: 2}); err == nil {
			break
		}
		t.Logf("seed %d: %v", seed, err)
	}
	if err != nil {
		t.Fatal(err)
	}
	V, M := r.Mesh.NumVertices(), r.Skin.NumJoints()
	t.Logf("%d shape / %d skeleton voxels, %d vertices, %d faces, %d joints (parents %v)", len(r.Coords), len(r.CoordsSkl),
		V, r.Mesh.NumFaces(), M, r.Skin.Parents)
	if V == 0 || M == 0 || len(r.Skin.Weights) != V*M {
		t.Fatalf("%d vertices, %d joints, %d weights", V, M, len(r.Skin.Weights))
	}
	for v := range V {
		s := 0.0
		for j := range M {
			s += float64(r.Skin.Weights[v*M+j])
		}
		if math.Abs(s-1) > 1e-4 {
			t.Fatalf("vertex %d: weights sum to %g", v, s)
		}
	}
	b, err := mesh.EncodeSkinnedGLB(r.Mesh, r.Skin)
	if err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	jl := le.Uint32(b[12:])
	var doc struct {
		Accessors []struct {
			Count int    `json:"count"`
			Type  string `json:"type"`
		} `json:"accessors"`
		Meshes []struct {
			Primitives []struct {
				Attributes map[string]int `json:"attributes"`
				Indices    int            `json:"indices"`
			} `json:"primitives"`
		} `json:"meshes"`
		Skins []struct {
			Joints []int `json:"joints"`
			IBM    int   `json:"inverseBindMatrices"`
		} `json:"skins"`
	}
	if !bytes.Equal(b[:4], []byte("glTF")) {
		t.Fatal("no glTF magic")
	}
	if err := json.Unmarshal(b[20:20+jl], &doc); err != nil {
		t.Fatal(err)
	}
	pr := doc.Meshes[0].Primitives[0]
	for _, a := range []string{"POSITION", "NORMAL", "COLOR_0", "JOINTS_0", "WEIGHTS_0"} {
		if doc.Accessors[pr.Attributes[a]].Count != V {
			t.Errorf("%s: %d values, want %d", a, doc.Accessors[pr.Attributes[a]].Count, V)
		}
	}
	if doc.Accessors[pr.Indices].Count != 3*r.Mesh.NumFaces() || len(doc.Skins[0].Joints) != M || doc.Accessors[doc.Skins[0].IBM].Count != M {
		t.Errorf("indices %d, skin joints %d, matrices %d", doc.Accessors[pr.Indices].Count, len(doc.Skins[0].Joints), doc.Accessors[doc.Skins[0].IBM].Count)
	}
}

// skl_mainland_only keeps the largest 6-connected component.
func TestAniGenLargestComponent(t *testing.T) {
	c := [][4]int32{{0, 0, 0, 0}, {0, 0, 0, 1}, {0, 1, 1, 1}, {0, 3, 3, 3}, {0, 3, 3, 4}, {0, 3, 4, 4}, {0, 5, 5, 5}}
	got := AniGenLargestComponent(c)
	if len(got) != 3 || got[0] != c[3] || got[2] != c[5] {
		t.Fatalf("kept %v", got)
	}
}
