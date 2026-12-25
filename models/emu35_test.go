package models

import (
	"math/rand/v2"
	"slices"
	"testing"
)

// TestEmu35KthLargest checks the quickselect behind the top-k filter
// against a sort, with many ties.
func TestEmu35KthLargest(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 200 {
		n := 1 + rng.IntN(300)
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(rng.IntN(1 + n/3))
		}
		s := slices.Clone(x)
		slices.Sort(s)
		k := 1 + rng.IntN(n)
		if got, want := kthLargest(slices.Clone(x), k), s[n-k]; got != want {
			t.Fatalf("n %d k %d: %v, want %v", n, k, got, want)
		}
	}
	if got := Emu35SizeTokens(55, 73); !slices.Equal(got, []int64{20, 20, 9, 22, 18}) {
		t.Errorf("size tokens %v", got)
	}
}
