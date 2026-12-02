package cli

import (
	"bytes"
	"strings"
	"testing"
	"time"
)

func TestDownloadLine(t *testing.T) {
	clock := time.Unix(0, 0)
	now := func() time.Time { return clock }
	const total = 100 << 20

	// Redirected stderr: a line at 0 %, then only every 10 %, and the last one.
	var buf bytes.Buffer
	p := downloadLine(&buf, false, "org/repo/model.safetensors", now)
	for done := int64(0); done <= total; done += total / 50 {
		clock = clock.Add(100 * time.Millisecond)
		p(done, total)
	}
	lines := strings.Split(strings.TrimSpace(buf.String()), "\n")
	if len(lines) < 10 || len(lines) > 12 {
		t.Fatalf("got %d lines, want about 11:\n%s", len(lines), buf.String())
	}
	if !strings.Contains(lines[len(lines)-1], "(100%") || !strings.Contains(lines[0], "org/repo/model.safetensors") {
		t.Fatalf("first/last line: %q / %q", lines[0], lines[len(lines)-1])
	}
	n := len(buf.String())
	p(total, total) // after completion: silent
	if len(buf.String()) != n {
		t.Fatal("printed after completion")
	}

	// Small files are silent.
	buf.Reset()
	q := downloadLine(&buf, false, "org/repo/config.json", now)
	q(0, 1024)
	q(1024, 1024)
	if buf.Len() != 0 {
		t.Fatalf("small file printed %q", buf.String())
	}

	// Terminal: redrawn with \r, ends with a newline.
	buf.Reset()
	r := downloadLine(&buf, true, "org/repo/model.safetensors", now)
	r(0, total)
	clock = clock.Add(time.Second)
	r(total, total)
	if s := buf.String(); !strings.HasPrefix(s, "\r") || !strings.HasSuffix(s, "\n") || !strings.Contains(s, "100.0%") {
		t.Fatalf("tty output %q", s)
	}
}
