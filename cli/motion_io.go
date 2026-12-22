package cli

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"

	"github.com/sushvibez/light/models"
)

// --- BVH ---------------------------------------------------------------------------

// bvhJoint is one ROOT / JOINT (or an End Site, which has no channels).
type bvhJoint struct {
	name     string
	parent   int
	offset   [3]float64
	channels []string
	endSite  bool
}

// bvhClip is a parsed BVH file: the joints in file order and the channel
// values of each frame.
type bvhClip struct {
	joints    []bvhJoint
	frames    [][]float64
	frameTime float64
}

func readBVH(path string) (*bvhClip, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<26)
	sc.Split(bufio.ScanWords)
	next := func() (string, error) {
		if !sc.Scan() {
			if err := sc.Err(); err != nil {
				return "", err
			}
			return "", io.ErrUnexpectedEOF
		}
		return sc.Text(), nil
	}
	num := func() (float64, error) {
		s, err := next()
		if err != nil {
			return 0, err
		}
		return strconv.ParseFloat(s, 64)
	}
	c := &bvhClip{}
	if t, err := next(); err != nil || !strings.EqualFold(t, "HIERARCHY") {
		return nil, fmt.Errorf("%s: not a BVH file", path)
	}
	stack := []int{}
	for {
		t, err := next()
		if err != nil {
			return nil, fmt.Errorf("%s: %w", path, err)
		}
		switch strings.ToUpper(t) {
		case "ROOT", "JOINT", "END":
			name, err := next()
			if err != nil {
				return nil, err
			}
			j := bvhJoint{name: name, parent: -1, endSite: strings.EqualFold(t, "END")}
			if j.endSite {
				j.name = ""
			}
			if len(stack) > 0 {
				j.parent = stack[len(stack)-1]
			}
			c.joints = append(c.joints, j)
		case "{":
			stack = append(stack, len(c.joints)-1)
		case "}":
			if len(stack) == 0 {
				return nil, fmt.Errorf("%s: unbalanced braces", path)
			}
			stack = stack[:len(stack)-1]
		case "OFFSET":
			j := &c.joints[len(c.joints)-1]
			for i := range 3 {
				if j.offset[i], err = num(); err != nil {
					return nil, fmt.Errorf("%s: OFFSET: %w", path, err)
				}
			}
		case "CHANNELS":
			n, err := num()
			if err != nil {
				return nil, err
			}
			j := &c.joints[len(c.joints)-1]
			for range int(n) {
				ch, err := next()
				if err != nil {
					return nil, err
				}
				j.channels = append(j.channels, strings.ToLower(ch))
			}
		case "MOTION":
			goto motion
		default:
			return nil, fmt.Errorf("%s: unexpected %q in the hierarchy", path, t)
		}
	}
motion:
	nch := 0
	for _, j := range c.joints {
		nch += len(j.channels)
	}
	var nf int
	for {
		t, err := next()
		if err != nil {
			return nil, err
		}
		if strings.EqualFold(t, "Frames:") {
			v, err := num()
			if err != nil {
				return nil, err
			}
			nf = int(v)
		} else if strings.EqualFold(t, "Frame") {
			if _, err := next(); err != nil { // Time:
				return nil, err
			}
			if c.frameTime, err = num(); err != nil {
				return nil, err
			}
			break
		}
	}
	for range nf {
		row := make([]float64, nch)
		for i := range row {
			if row[i], err = num(); err != nil {
				return nil, fmt.Errorf("%s: frame %d: %w", path, len(c.frames), err)
			}
		}
		c.frames = append(c.frames, row)
	}
	if len(c.frames) == 0 || c.frameTime <= 0 {
		return nil, fmt.Errorf("%s: no frames", path)
	}
	return c, nil
}

func axisMat(axis byte, deg float64) [9]float64 {
	s, c := math.Sincos(deg * math.Pi / 180)
	switch axis {
	case 'x':
		return [9]float64{1, 0, 0, 0, c, -s, 0, s, c}
	case 'y':
		return [9]float64{c, 0, s, 0, 1, 0, -s, 0, c}
	}
	return [9]float64{c, -s, 0, s, c, 0, 0, 0, 1}
}

func mul3(a, b [9]float64) [9]float64 {
	var r [9]float64
	for i := range 3 {
		for j := range 3 {
			r[i*3+j] = a[i*3]*b[j] + a[i*3+1]*b[3+j] + a[i*3+2]*b[6+j]
		}
	}
	return r
}

// zyxDegrees returns the angles (z, y, x) in degrees with R = Rz·Ry·Rx.
func zyxDegrees(r [9]float64) (z, y, x float64) {
	sy := -r[6]
	if math.Abs(sy) < 0.999999 {
		y = math.Asin(sy)
		x = math.Atan2(r[7], r[8])
		z = math.Atan2(r[3], r[0])
	} else {
		y = math.Copysign(math.Pi/2, sy)
		z = math.Atan2(-r[1], r[4])
	}
	k := 180 / math.Pi
	return z * k, y * k, x * k
}

// skeleton returns the clip's joints (End Sites left out) as a
// MotionBricksSkeleton scaled to metres, and each joint's index in c.joints.
func (c *bvhClip) skeleton(scale float64) (*models.MotionBricksSkeleton, []int) {
	sk := &models.MotionBricksSkeleton{}
	var idx []int
	remap := map[int]int{}
	for i, j := range c.joints {
		if j.endSite {
			continue
		}
		remap[i] = len(idx)
		idx = append(idx, i)
		p := -1
		if j.parent >= 0 {
			p = remap[j.parent]
		}
		sk.Names = append(sk.Names, j.name)
		sk.Parents = append(sk.Parents, p)
		sk.Reference = append(sk.Reference, models.MBTransform{
			P: [3]float64{j.offset[0] * scale, j.offset[1] * scale, j.offset[2] * scale}, Q: [4]float64{0, 0, 0, 1}})
	}
	return sk, idx
}

// pose reads frame f as local transforms (positions scaled to metres).
func (c *bvhClip) pose(f int, scale float64, idx []int) models.MotionBricksPose {
	row := c.frames[f]
	off := make([]int, len(c.joints))
	n := 0
	for i, j := range c.joints {
		off[i] = n
		n += len(j.channels)
	}
	p := make(models.MotionBricksPose, len(idx))
	for k, ji := range idx {
		j := c.joints[ji]
		pos := j.offset
		r := [9]float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
		for ci, ch := range j.channels {
			v := row[off[ji]+ci]
			switch ch {
			case "xposition":
				pos[0] += v
			case "yposition":
				pos[1] += v
			case "zposition":
				pos[2] += v
			case "xrotation", "yrotation", "zrotation":
				r = mul3(r, axisMat(ch[0], v))
			}
		}
		p[k] = models.MBTransform{P: [3]float64{pos[0] * scale, pos[1] * scale, pos[2] * scale}, Q: models.MBMatToQuat(r)}
	}
	return p
}

// autoScale guesses the clip's unit: centimetres (0.01) when the rest
// skeleton is taller than 5 units, else metres.
func (c *bvhClip) autoScale() float64 {
	sk, _ := c.skeleton(1)
	w := make([][3]float64, len(sk.Names))
	lo, hi := math.Inf(1), math.Inf(-1)
	for j := range sk.Names {
		if p := sk.Parents[j]; p >= 0 {
			for i := range 3 {
				w[j][i] = w[p][i] + sk.Reference[j].P[i]
			}
		}
		lo, hi = math.Min(lo, w[j][1]), math.Max(hi, w[j][1])
	}
	if hi-lo > 5 {
		return 0.01
	}
	return 1
}

// writeBVH writes frames on c's hierarchy (End Sites kept): the root with
// position and ZYX rotation channels, the other joints with ZYX rotations.
// Positions are divided by scale back to the clip's unit.
func writeBVH(path string, c *bvhClip, idx []int, frames []models.MotionBricksPose, scale, fps float64) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	fmt.Fprintln(w, "HIERARCHY")
	children := make([][]int, len(c.joints))
	for i, j := range c.joints {
		if j.parent >= 0 {
			children[j.parent] = append(children[j.parent], i)
		}
	}
	var emit func(i, depth int)
	emit = func(i, depth int) {
		j := c.joints[i]
		ind := strings.Repeat("\t", depth)
		switch {
		case j.endSite:
			fmt.Fprintf(w, "%sEnd Site\n", ind)
		case j.parent < 0:
			fmt.Fprintf(w, "%sROOT %s\n", ind, j.name)
		default:
			fmt.Fprintf(w, "%sJOINT %s\n", ind, j.name)
		}
		fmt.Fprintf(w, "%s{\n%s\tOFFSET %g %g %g\n", ind, ind, j.offset[0], j.offset[1], j.offset[2])
		if !j.endSite {
			if j.parent < 0 {
				fmt.Fprintf(w, "%s\tCHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n", ind)
			} else {
				fmt.Fprintf(w, "%s\tCHANNELS 3 Zrotation Yrotation Xrotation\n", ind)
			}
		}
		for _, ch := range children[i] {
			emit(ch, depth+1)
		}
		fmt.Fprintf(w, "%s}\n", ind)
	}
	for i, j := range c.joints {
		if j.parent < 0 {
			emit(i, 0)
		}
	}
	fmt.Fprintf(w, "MOTION\nFrames: %d\nFrame Time: %.8f\n", len(frames), 1/fps)
	for _, p := range frames {
		var vals []string
		for k, ji := range idx {
			if c.joints[ji].parent < 0 {
				o := c.joints[ji].offset
				for i := range 3 {
					vals = append(vals, strconv.FormatFloat(p[k].P[i]/scale-o[i], 'f', 6, 64))
				}
			}
			z, y, x := zyxDegrees(models.MBQuatToMat(p[k].Q))
			vals = append(vals, strconv.FormatFloat(z, 'f', 5, 64), strconv.FormatFloat(y, 'f', 5, 64), strconv.FormatFloat(x, 'f', 5, 64))
		}
		fmt.Fprintln(w, strings.Join(vals, " "))
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// --- G1 robot CSV ------------------------------------------------------------------

// g1CSV is MotionBricks' robot motion CSV: Frame, root translation (cm),
// root rotation (extrinsic XYZ Euler, degrees), then one column per joint
// angle (degrees).
type g1CSV struct {
	header []string
	frames [][]float32 // qpos: metres, quaternion x, y, z, w, radians
}

func readG1CSV(path string) (*g1CSV, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	lines := strings.Split(strings.TrimPrefix(string(raw), "\xef\xbb\xbf"), "\n")
	c := &g1CSV{}
	for li, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		cols := strings.Split(line, ",")
		if c.header == nil {
			if len(cols) != 7+29 || strings.TrimSpace(cols[0]) != "Frame" {
				return nil, fmt.Errorf("%s: want the columns Frame, root_translateX..root_rotateZ and 29 joint angles", path)
			}
			c.header = cols
			continue
		}
		if len(cols) != len(c.header) {
			return nil, fmt.Errorf("%s:%d: %d columns, want %d", path, li+1, len(cols), len(c.header))
		}
		v := make([]float64, len(cols))
		for i, s := range cols {
			if v[i], err = strconv.ParseFloat(strings.TrimSpace(s), 64); err != nil {
				return nil, fmt.Errorf("%s:%d: %w", path, li+1, err)
			}
		}
		q := make([]float32, models.MotionBricksG1Coords)
		for i := range 3 {
			q[i] = float32(v[1+i] * 0.01)
		}
		r := mul3(mul3(axisMat('z', v[6]), axisMat('y', v[5])), axisMat('x', v[4]))
		rq := models.MBMatToQuat(r)
		for i := range 4 {
			q[3+i] = float32(rq[i])
		}
		for i := range 29 {
			q[7+i] = float32(v[7+i] * math.Pi / 180)
		}
		c.frames = append(c.frames, q)
	}
	if len(c.frames) == 0 {
		return nil, fmt.Errorf("%s: no frames", path)
	}
	return c, nil
}

func writeG1CSV(path string, header []string, frames [][]float32) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriter(f)
	fmt.Fprintln(w, strings.Join(header, ","))
	for fi, q := range frames {
		vals := []string{strconv.Itoa(fi)}
		for i := range 3 {
			vals = append(vals, strconv.FormatFloat(float64(q[i])*100, 'f', 5, 64))
		}
		r := models.MBQuatToMat([4]float64{float64(q[3]), float64(q[4]), float64(q[5]), float64(q[6])})
		z, y, x := zyxDegrees(r)
		for _, a := range []float64{x, y, z} {
			vals = append(vals, strconv.FormatFloat(a, 'f', 5, 64))
		}
		for i := range 29 {
			vals = append(vals, strconv.FormatFloat(float64(q[7+i])*180/math.Pi, 'f', 5, 64))
		}
		fmt.Fprintln(w, strings.Join(vals, ","))
	}
	if err := w.Flush(); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
