//go:build !nowebgpu

package webgpu

import (
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/sushvibez/light/internal/wgpudev"
)

// Attention splitting. A long attention call is cut into dispatches of
// whole work items (query rows or query blocks), each submitted on its own,
// so that no single dispatch comes near the Windows GPU watchdog (2 s; one
// dispatch over all heads at 4096 tokens lost the D3D12 device) or the
// equivalent on other systems, while keeping the dispatches few on a fast
// GPU. How much work fits in a dispatch differs by about 100x between GPUs,
// so it is measured on the device rather than fixed:
//
//   - each kernel starts with a small budget (attnRowStart / attnTiledStart
//     multiply-adds, under 100 ms even at 1 GFLOP/s), so a slow GPU is safe
//     from the first dispatch;
//   - while the budget is unsettled, every dispatch of a split call is
//     submitted and waited for, and timed: the first one only warms up (its
//     shader may compile during it), later ones give a rate; while they
//     take under attnSettle the budget grows by at most attnGrow per
//     dispatch (a short dispatch is dominated by the submit-and-wait
//     overhead, so its rate is an underestimate);
//   - a dispatch of at least attnSettle settles the budget at the rate
//     times attnTarget, about 75 ms a dispatch; a slow GPU's budget
//     shrinks the same way. After attnProbes timed dispatches the budget
//     settles where it is, so calls that never need long dispatches stop
//     paying for the waits.
//
// The calibration happens once per kernel and process, inside the first
// call that needs splitting (eagerly or while recording a plan: a plan
// keeps whatever sizes the recording used). Calls that fit in one budget
// run as one dispatch and are never timed. LIGHT_WEBGPU_ATTN_SLOW=f
// multiplies the measured times by f, to test what a GPU f times slower
// would do.
const (
	attnRowStart   = 1 << 24
	attnTiledStart = 1 << 26
	attnTarget     = 75 * time.Millisecond
	attnSettle     = 20 * time.Millisecond
	attnGrow       = 4
	attnProbes     = 8
	attnMaxBudget  = 1 << 40
)

// attnSplitter sizes the dispatches of one attention kernel.
type attnSplitter struct {
	start   int
	mu      sync.Mutex
	budget  int  // multiply-adds per dispatch
	warm    bool // a first dispatch has been timed (and ignored)
	probes  int  // dispatches timed since
	settled bool // the budget is final
}

var (
	attnRowSplit   = &attnSplitter{start: attnRowStart, budget: attnRowStart}
	attnTiledSplit = &attnSplitter{start: attnTiledStart, budget: attnTiledStart}
)

func (s *attnSplitter) state() (budget int, settled bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.budget, s.settled
}

// reset forgets the measurements (tests).
func (s *attnSplitter) reset() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.budget, s.warm, s.settled, s.probes = s.start, false, false, 0
}

// attnSlow is the LIGHT_WEBGPU_ATTN_SLOW factor (1 when unset).
func attnSlow() float64 {
	if f, err := strconv.ParseFloat(os.Getenv("LIGHT_WEBGPU_ATTN_SLOW"), 64); err == nil && f > 0 {
		return f
	}
	return 1
}

// observe updates the budget from a dispatch of mac multiply-adds that took
// el (submit to completion).
func (s *attnSplitter) observe(mac int, el time.Duration) {
	el = time.Duration(float64(el) * attnSlow())
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.settled {
		return
	}
	if !s.warm {
		s.warm = true
		return
	}
	next := attnMaxBudget
	if el > 0 {
		next = int(min(float64(attnMaxBudget), float64(mac)/el.Seconds()*attnTarget.Seconds()))
	}
	if el >= attnSettle {
		s.budget, s.settled = max(1, next), true
		return
	}
	s.budget = max(s.budget, min(next, s.budget*attnGrow))
	s.probes++
	s.settled = s.probes >= attnProbes
}

// run calls f for consecutive runs [first, first+n) of items work items of
// mac multiply-adds each. With fixed > 0 the runs hold at most fixed
// multiply-adds (at least one item); otherwise the splitter's budget sizes
// them, measuring the device while it is unsettled. A call that fits in
// one run is one dispatch; a split call submits each run on its own.
func (s *attnSplitter) run(d *wgpudev.Device, fixed, items, mac int, f func(first, n int) error) error {
	mac = max(mac, 1)
	budget, settled := s.state()
	if fixed > 0 {
		budget, settled = fixed, true
	}
	if items <= max(1, budget/mac) {
		return f(0, items)
	}
	synced := false
	for first := 0; first < items; {
		if fixed <= 0 {
			budget, settled = s.state()
		}
		n := min(max(1, budget/mac), items-first)
		if !settled && !synced {
			d.Synchronize() // earlier work stays out of the first timing
			if err := d.Err(); err != nil {
				return err
			}
			synced = true
		}
		t0 := time.Now()
		if err := f(first, n); err != nil {
			return err
		}
		d.Submit()
		if !settled {
			d.Synchronize()
			if err := d.Err(); err != nil {
				return err
			}
			s.observe(n*mac, time.Since(t0))
		}
		first += n
	}
	return nil
}
