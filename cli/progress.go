package cli

import (
	"fmt"
	"os"
	"time"
)

// stepPrinter prints one line per denoising step with its time: "step 3/8
// 1.2 s". A line each, not a line redrawn with "\r", so that a log read
// line by line (light-remote, a file, CI) shows the progress as it happens.
// i counts from 0. The first step's time includes what ran before it.
func stepPrinter(prefix string) func(i, n int) {
	last := time.Now()
	return func(i, n int) {
		now := time.Now()
		fmt.Fprintf(os.Stderr, "%sstep %d/%d  %.1f s\n", prefix, i+1, n, now.Sub(last).Seconds())
		last = now
	}
}
