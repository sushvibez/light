package diffusion

import (
	"bufio"
	"fmt"
	"image"
	"image/color"
	"io"
	"math"
	"math/rand/v2"
	"strconv"
	"strings"
)

// Matrix-Game renders what a game engine draws: the engine turns the
// player's keys and mouse into a low-poly frame, the model re-renders it.
// The release's engines (a C++ shooter and a racing game) are not part of
// Light; ToyWorld is a stand-in for trying the model from an action script
// alone: a flat-shaded courtyard of boxes (stone walls, towers, trees, a
// ground grid, a sky gradient) seen by a first-person camera the actions
// move. For real gameplay feed the engine's clean RGB recording instead.

// WorldAction is one line of an action script: keys held for Frames frames.
type WorldAction struct {
	Keys   []string // w, a, s, d (move), left, right (turn), up, down (look), space (jump), idle
	Frames int
}

var worldKeys = map[string]bool{"w": true, "a": true, "s": true, "d": true, "left": true, "right": true,
	"up": true, "down": true, "space": true, "idle": true}

// ParseWorldActions reads an action script: one action a line, keys
// joined by '+' then the number of frames, '#' comments, e.g.
//
//	w 24          # walk forward for 24 frames
//	w+right 16    # walk and turn right
//	idle 8
func ParseWorldActions(r io.Reader) ([]WorldAction, error) {
	var out []WorldAction
	sc := bufio.NewScanner(r)
	for n := 1; sc.Scan(); n++ {
		line := sc.Text()
		if i := strings.IndexByte(line, '#'); i >= 0 {
			line = line[:i]
		}
		f := strings.Fields(line)
		if len(f) == 0 {
			continue
		}
		if len(f) != 2 {
			return nil, fmt.Errorf("action script line %d: want <keys> <frames>, got %q", n, line)
		}
		k, err := strconv.Atoi(f[1])
		if err != nil || k < 1 {
			return nil, fmt.Errorf("action script line %d: frames %q", n, f[1])
		}
		a := WorldAction{Frames: k}
		for _, key := range strings.Split(strings.ToLower(f[0]), "+") {
			if !worldKeys[key] {
				return nil, fmt.Errorf("action script line %d: unknown key %q (w a s d left right up down space idle)", n, key)
			}
			a.Keys = append(a.Keys, key)
		}
		out = append(out, a)
	}
	return out, sc.Err()
}

type worldBox struct {
	min, max [3]float64
	col      [3]float64
}

// ToyWorld is the stand-in engine's scene and player.
type ToyWorld struct {
	boxes            []worldBox
	x, z, yaw, pitch float64 // eye position on the ground plane, view angles (radians)
	y, vy            float64 // eye height and vertical speed (jumps)
	Speed, Turn      float64 // metres and degrees per second
}

// NewToyWorld builds the courtyard (seeded tree placement).
func NewToyWorld(seed uint64) *ToyWorld {
	r := rand.New(rand.NewPCG(seed, 0x70f))
	w := &ToyWorld{y: 1.7, Speed: 4, Turn: 75}
	stone := [3]float64{0.55, 0.53, 0.5}
	dark := [3]float64{0.42, 0.4, 0.38}
	add := func(x0, y0, z0, x1, y1, z1 float64, c [3]float64) {
		w.boxes = append(w.boxes, worldBox{[3]float64{x0, y0, z0}, [3]float64{x1, y1, z1}, c})
	}
	// Curtain walls around a 60 x 60 m courtyard, with a gate gap ahead.
	add(-30, 0, 30, -4, 7, 32, stone)
	add(4, 0, 30, 30, 7, 32, stone)
	add(-4, 5, 30, 4, 7, 32, dark)
	add(-30, 0, -32, 30, 7, -30, stone)
	add(-32, 0, -30, -30, 7, 30, stone)
	add(30, 0, -30, 32, 7, 30, stone)
	// Crenellations on the front wall.
	for x := -30.0; x < 30; x += 3 {
		add(x, 7, 30, x+1.5, 8, 32, stone)
	}
	// Corner towers and a keep.
	for _, c := range [][2]float64{{-31, -31}, {31, -31}, {-31, 31}, {31, 31}} {
		add(c[0]-3, 0, c[1]-3, c[0]+3, 13, c[1]+3, dark)
	}
	add(-8, 0, -24, 8, 16, -14, stone)
	add(-3, 16, -21, 3, 22, -17, dark)
	// Trees: brown trunks under green crowns.
	for range 14 {
		x, z := -26+52*r.Float64(), -10+36*r.Float64()
		if math.Abs(x) < 4 && z > -2 {
			continue
		}
		add(x-0.25, 0, z-0.25, x+0.25, 2.2, z+0.25, [3]float64{0.4, 0.27, 0.15})
		s := 1 + 0.6*r.Float64()
		add(x-s, 2.2, z-s, x+s, 2.2+2*s, z+s, [3]float64{0.2, 0.45 + 0.15*r.Float64(), 0.18})
	}
	// Crates and a well.
	add(6, 0, 8, 7.2, 1.2, 9.2, [3]float64{0.6, 0.42, 0.22})
	add(7.4, 0, 8.3, 8.4, 1, 9.3, [3]float64{0.6, 0.42, 0.22})
	add(-9, 0, 4, -7, 1, 6, dark)
	w.z = 18 // start near the gate, looking in (−z)
	return w
}

// Step applies one frame of keys at fps.
func (w *ToyWorld) Step(keys []string, fps float64) {
	dt := 1 / fps
	var fwd, side float64
	for _, k := range keys {
		switch k {
		case "w":
			fwd++
		case "s":
			fwd--
		case "a":
			side--
		case "d":
			side++
		case "left":
			w.yaw -= w.Turn * math.Pi / 180 * dt
		case "right":
			w.yaw += w.Turn * math.Pi / 180 * dt
		case "up":
			w.pitch = math.Min(w.pitch+w.Turn*math.Pi/180*dt/2, 0.6)
		case "down":
			w.pitch = math.Max(w.pitch-w.Turn*math.Pi/180*dt/2, -0.6)
		case "space":
			if w.y <= 1.7 {
				w.vy = 4
			}
		}
	}
	// Forward is −z at yaw 0, right is +x.
	fx, fz := math.Sin(w.yaw), -math.Cos(w.yaw)
	rx, rz := math.Cos(w.yaw), math.Sin(w.yaw)
	nx := w.x + (fwd*fx+side*rx)*w.Speed*dt
	nz := w.z + (fwd*fz+side*rz)*w.Speed*dt
	if !w.blocked(nx, nz) {
		w.x, w.z = nx, nz
	}
	w.vy -= 9.8 * dt
	w.y = math.Max(1.7, w.y+w.vy*dt)
}

func (w *ToyWorld) blocked(x, z float64) bool {
	for _, b := range w.boxes {
		if b.min[1] < 1.5 && x > b.min[0]-0.3 && x < b.max[0]+0.3 && z > b.min[2]-0.3 && z < b.max[2]+0.3 {
			return true
		}
	}
	return false
}

// Render draws the current view at width x height (vertical field of
// view 70 degrees).
func (w *ToyWorld) Render(width, height int) *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, width, height))
	sun := norm3([3]float64{0.4, 0.8, 0.45})
	cy, sy := math.Cos(w.yaw), math.Sin(w.yaw)
	cp, sp := math.Cos(w.pitch), math.Sin(w.pitch)
	fwd := [3]float64{sy * cp, sp, -cy * cp}
	right := [3]float64{cy, 0, sy}
	up := cross3(right, fwd)
	th := math.Tan(35 * math.Pi / 180)
	aspect := float64(width) / float64(height)
	eye := [3]float64{w.x, w.y, w.z}
	for py := range height {
		v := (1 - 2*(float64(py)+0.5)/float64(height)) * th
		for px := range width {
			u := (2*(float64(px)+0.5)/float64(width) - 1) * th * aspect
			d := norm3([3]float64{fwd[0] + u*right[0] + v*up[0], fwd[1] + u*right[1] + v*up[1], fwd[2] + u*right[2] + v*up[2]})
			col := w.shade(eye, d, sun)
			img.SetRGBA(px, py, color.RGBA{toByte(col[0]), toByte(col[1]), toByte(col[2]), 255})
		}
	}
	return img
}

func (w *ToyWorld) shade(o, d, sun [3]float64) [3]float64 {
	best := math.Inf(1)
	var col, n [3]float64
	hit := false
	for _, b := range w.boxes {
		t, nn, ok := rayBox(o, d, b)
		if ok && t < best {
			best, col, n, hit = t, b.col, nn, true
		}
	}
	if d[1] < 0 {
		if t := -o[1] / d[1]; t < best {
			p := [3]float64{o[0] + t*d[0], 0, o[2] + t*d[2]}
			g := 0.36 + 0.04*float64((int(math.Floor(p[0]/2))+int(math.Floor(p[2]/2)))&1)
			if math.Abs(p[0]) < 2.5 && p[2] > -14 {
				col = [3]float64{0.62, 0.56, 0.45} // a dirt path to the keep
			} else {
				col = [3]float64{0.25, g + 0.12, 0.2}
			}
			best, n, hit = t, [3]float64{0, 1, 0}, true
		}
	}
	if !hit {
		// Sky: pale at the horizon, blue above; a mountain band far off.
		h := math.Max(d[1], 0)
		a := math.Atan2(d[0], -d[2])
		ridge := 0.06 + 0.04*math.Sin(3*a) + 0.02*math.Sin(7*a+1)
		if h < ridge {
			if h > ridge-0.025 {
				return [3]float64{0.92, 0.94, 0.96}
			}
			return [3]float64{0.5, 0.55, 0.62}
		}
		return [3]float64{0.62 - 0.35*h, 0.75 - 0.3*h, 0.92 - 0.1*h}
	}
	l := 0.45 + 0.55*math.Max(0, dot3(n, sun))
	fog := math.Min(1, best/140)
	for i := range 3 {
		col[i] = col[i]*l*(1-fog) + [3]float64{0.7, 0.78, 0.88}[i]*fog
	}
	return col
}

// rayBox is the slab test: the entry distance and face normal.
func rayBox(o, d [3]float64, b worldBox) (float64, [3]float64, bool) {
	t0, t1 := -math.MaxFloat64, math.MaxFloat64
	axis, sign := -1, 0.0
	for i := range 3 {
		if math.Abs(d[i]) < 1e-12 {
			if o[i] < b.min[i] || o[i] > b.max[i] {
				return 0, [3]float64{}, false
			}
			continue
		}
		a, c := (b.min[i]-o[i])/d[i], (b.max[i]-o[i])/d[i]
		s := -1.0
		if a > c {
			a, c, s = c, a, 1
		}
		if a > t0 {
			t0, axis, sign = a, i, s
		}
		t1 = math.Min(t1, c)
		if t0 > t1 {
			return 0, [3]float64{}, false
		}
	}
	if t0 <= 1e-6 || axis < 0 {
		return 0, [3]float64{}, false
	}
	var n [3]float64
	n[axis] = sign
	return t0, n, true
}

func dot3(a, b [3]float64) float64 { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }

func cross3(a, b [3]float64) [3]float64 {
	return [3]float64{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}

func norm3(a [3]float64) [3]float64 {
	l := math.Sqrt(dot3(a, a))
	return [3]float64{a[0] / l, a[1] / l, a[2] / l}
}

func toByte(x float64) uint8 { return uint8(math.Round(255 * math.Max(0, math.Min(1, x)))) }

// RenderActions plays an action script in a fresh ToyWorld: one frame for
// the starting view, then one per action frame, with each frame's keys.
func RenderActions(actions []WorldAction, width, height int, fps float64, seed uint64) ([]image.Image, [][]string) {
	w := NewToyWorld(seed)
	frames := []image.Image{w.Render(width, height)}
	keys := [][]string{nil}
	for _, a := range actions {
		for range a.Frames {
			w.Step(a.Keys, fps)
			frames = append(frames, w.Render(width, height))
			keys = append(keys, a.Keys)
		}
	}
	return frames, keys
}
