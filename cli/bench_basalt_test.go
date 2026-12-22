package cli

import (
	"github.com/sushvibez/light/internal/testtmp"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestBasaltFixtures(t *testing.T) {
	dir := testtmp.Dir(t)
	path := filepath.Join(dir, "prefill.ids")
	if err := os.WriteFile(path, []byte("1,2\r\n10,11,12,13\n\n7\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	parts, err := readIDLines(path)
	if err != nil {
		t.Fatal(err)
	}
	if len(parts) != 3 || !slices.Equal(parts[1], []int32{10, 11, 12, 13}) {
		t.Fatalf("lines %v", parts)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	// 16K: the body once; 64K: four times; 6K: cut to round(4·6/16) = 2.
	for depth, body := range map[int][]int32{16384: {10, 11, 12, 13}, 65536: slices.Repeat([]int32{10, 11, 12, 13}, 4), 6144: {10, 11}} {
		ids := basaltPrefillIDs(parts, depth, rng)
		if !slices.Equal(ids[:2], []int32{1, 2}) || !slices.Equal(ids[6:len(ids)-1], body) || ids[len(ids)-1] != 7 {
			t.Errorf("depth %d: %v", depth, ids)
		}
		for _, n := range ids[2:6] {
			if n < 1000 || n > 150000 {
				t.Errorf("depth %d: nonce %d", depth, n)
			}
		}
	}
	if d, err := parseDepths("16k, 65536,none"); err != nil || !slices.Equal(d, []int{16384, 65536}) {
		t.Errorf("depths %v, %v", d, err)
	}
}
