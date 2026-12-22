package cli

import (
	"fmt"
	"os"
	"sync"
	"time"

	"github.com/sushvibez/light/hub"
)

// quietDownloadBytes: files below this size (configs, tokenizers) download
// without a progress line.
const quietDownloadBytes = 8 << 20

// installDownloadProgress makes every Hub download that has no progress
// reporter of its own (light image / video / tts / run …) print one: a
// redrawn line on a terminal, a line every 10 % (or 30 s) when stderr is
// redirected. `light pull` keeps its own bars.
func installDownloadProgress() {
	tty := false
	if st, err := os.Stderr.Stat(); err == nil && st.Mode()&os.ModeCharDevice != 0 {
		tty = true
	}
	hub.SetDefaultProgress(func(repo, name string) hub.Progress {
		return downloadLine(os.Stderr, tty, repo+"/"+name, time.Now)
	})
}

// downloadLine returns the progress callback for one file, writing to w.
func downloadLine(w interface{ Write([]byte) (int, error) }, tty bool, label string, now func() time.Time) hub.Progress {
	var (
		mu       sync.Mutex
		start    time.Time
		first    int64 = -1
		last     time.Time
		lastPct  = -100.0
		finished bool
	)
	label = trim(label, 56)
	return func(done, total int64) {
		mu.Lock()
		defer mu.Unlock()
		if finished || (total > 0 && total < quietDownloadBytes) {
			return
		}
		t := now()
		if first < 0 {
			first, start = done, t // a resumed download starts part-way
		}
		complete := total > 0 && done >= total
		pct := 0.0
		if total > 0 {
			pct = 100 * float64(done) / float64(total)
		}
		rate := float64(done-first) / max(t.Sub(start).Seconds(), 1e-3) / (1 << 20)
		size := gb(done)
		if total > 0 {
			size += " / " + gb(total)
		}
		if tty {
			if !complete && !last.IsZero() && t.Sub(last) < 250*time.Millisecond {
				return
			}
			last = t
			fmt.Fprintf(w, "\r  downloading %-56s %17s %5.1f%% %7.1f MB/s", label, size, pct, rate)
			if complete {
				fmt.Fprintln(w)
				finished = true
			}
			return
		}
		if !complete && pct-lastPct < 10 && t.Sub(last) < 30*time.Second {
			return
		}
		last, lastPct = t, pct
		fmt.Fprintf(w, "  downloading %s: %s (%.0f%%, %.1f MB/s)\n", label, size, pct, rate)
		finished = complete
	}
}
