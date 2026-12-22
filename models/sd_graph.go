package models

import (
	"fmt"
	"runtime"
	"slices"

	"github.com/sushvibez/light/device"
	"github.com/sushvibez/light/internal/cudart"
	"github.com/sushvibez/light/storage"
	"github.com/sushvibez/light/tensor"
)

// sdGraphs replays a restyle session's passes (the UNet with its ControlNets,
// the VAE's two halves) as CUDA graphs: a frame's several hundred launches
// become one each. A pass is captured once an earlier frame ran it eagerly
// with the same weights, settings and sizes, so whatever changes every frame
// (a LoRA cross-fade) stays eager. The passes run one after the other, so
// their graphs share their buffers. nil: everything eager.
type sdGraphs struct {
	dev      device.Device
	passes   map[string]*sdGraph
	arena    storage.CUDAArena
	frame    int
	replays  int
	replayed bool // the last pass was a replay: it left nothing to collect
}

type sdGraph struct {
	state  []any // what the launches depend on; holding the weights keeps their addresses
	in     []*tensor.Tensor
	out    *tensor.Tensor
	exec   uintptr
	frame  int // the first with this state
	nodes  int
	failed bool
}

// newSDGraphs is nil off CUDA and with LIGHT_CUDA_GRAPHS=0.
func newSDGraphs(dev device.Device) *sdGraphs {
	if !device.IsCUDA(dev) || decodeGraphsOff() {
		return nil
	}
	return &sdGraphs{dev: dev, passes: map[string]*sdGraph{}}
}

// sdState is a pass's state: weights and settings (comparable values).
func sdState(ps []*tensor.Tensor, settings ...any) []any {
	s := make([]any, 0, len(ps)+len(settings))
	for _, p := range ps {
		s = append(s, p)
	}
	return append(s, settings...)
}

// run is f(in), replayed where it can be. f must depend on nothing but in
// (entries may be nil) and state, and name says which pass it is.
func (gs *sdGraphs) run(name string, state []any, f func(in []*tensor.Tensor) (*tensor.Tensor, error), in ...*tensor.Tensor) (*tensor.Tensor, error) {
	if gs == nil {
		return f(in)
	}
	for _, x := range in {
		if x == nil {
			state = append(state, nil)
		} else {
			state = append(state, fmt.Sprint(x.DType(), x.Shape().Dims()))
		}
	}
	gs.replayed = false
	g := gs.passes[name]
	if g == nil || !slices.Equal(g.state, state) {
		gs.drop(name)
		gs.passes[name] = &sdGraph{state: state, frame: gs.frame}
		return f(in)
	}
	if !g.failed && g.exec == 0 && g.frame != gs.frame {
		if err := gs.capture(g, f, in); err != nil {
			gs.drop(name)
			g.failed, gs.passes[name] = true, g
			graphNote("restyle's "+name+" pass runs without a graph", err)
		}
	}
	if g.exec == 0 {
		return f(in)
	}
	for i, x := range in {
		if x != nil {
			if err := g.in[i].Assign(x); err != nil {
				return nil, err
			}
		}
	}
	if err := cudart.GraphLaunch(g.exec, cudart.Stream()); err != nil {
		return nil, err
	}
	gs.replays++
	gs.replayed = true
	// The next launch writes g.out again.
	out, err := tensor.Empty(g.out.DType(), g.out.Shape().Dims(), g.out.Device())
	if err != nil {
		return nil, err
	}
	return out, out.CopyFrom(g.out)
}

func (gs *sdGraphs) capture(g *sdGraph, f func([]*tensor.Tensor) (*tensor.Tensor, error), in []*tensor.Tensor) error {
	if err := cudart.DeviceSynchronize(); err != nil {
		return err
	}
	if cudart.Stream() == 0 {
		s, err := cudart.StreamCreate()
		if err != nil {
			return err
		}
		cudart.SetStream(s)
	}
	g.in = make([]*tensor.Tensor, len(in))
	for i, x := range in {
		if x == nil {
			continue
		}
		var err error
		if g.in[i], err = tensor.Empty(x.DType(), x.Shape().Dims(), x.Device()); err != nil {
			return err
		}
	}
	gs.arena.Open()
	defer gs.arena.Seal()
	var err error
	g.exec, g.nodes, err = recordGraph(cudart.Stream(), func() (err error) {
		if g.out, err = f(g.in); err == nil {
			g.out, err = g.out.Contiguous()
		}
		return err
	})
	return err
}

// drop forgets a pass; with the last graph the buffers go too.
func (gs *sdGraphs) drop(name string) {
	g := gs.passes[name]
	delete(gs.passes, name)
	if g == nil || g.in == nil {
		return
	}
	_ = cudart.DeviceSynchronize()
	if g.exec != 0 {
		_ = cudart.GraphExecDestroy(g.exec)
	}
	g.exec, g.in, g.out = 0, nil, nil
	for _, o := range gs.passes {
		if o.exec != 0 {
			return
		}
	}
	gs.arena.Close()
}

func (gs *sdGraphs) close() {
	if gs == nil {
		return
	}
	for name := range gs.passes {
		gs.drop(name)
	}
	gs.replayed = false
}

// nextFrame starts a frame.
func (gs *sdGraphs) nextFrame() {
	if gs != nil {
		gs.frame++
	}
}

// collect is runtime.GC, which returns an eager pass's buffers to the pool,
// unless the last pass was a replay and has none.
func (gs *sdGraphs) collect() {
	if gs == nil || !gs.replayed {
		runtime.GC()
	}
}

// predict is one noise prediction, replayed where it can be.
func (r *sdLoop) predict(xin, temb *tensor.Tensor, c sdCond) (*tensor.Tensor, error) {
	if r.graphs == nil || r.unet.ip != nil {
		return r.predictEager(xin, temb, c)
	}
	state := sdState(r.unet.Parameters(), r.unetDT)
	for _, l := range r.loras {
		state = append(state, l, l.Weight())
	}
	in := []*tensor.Tensor{xin, temb, c.Ctx, c.AddEmb, r.mask, r.maskedLat}
	n := len(in)
	for _, ctl := range r.controls {
		state = append(state, ctl.net, ctl.scale)
		in = append(in, ctl.image)
	}
	return r.graphs.run("unet", state, func(in []*tensor.Tensor) (*tensor.Tensor, error) {
		q := *r
		q.mask, q.maskedLat = in[4], in[5]
		q.controls = slices.Clone(r.controls)
		for i := range q.controls {
			q.controls[i].image = in[n+i]
		}
		return q.predictEager(in[0], in[1], sdCond{Ctx: in[2], AddEmb: in[3]})
	}, in...)
}
