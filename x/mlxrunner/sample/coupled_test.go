//go:build mlx

package sample

import (
	"math"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

func TestCoupledGumbelIsFiniteAndPositionKeyed(t *testing.T) {
	a := CoupledGumbel(42, 3, 7)
	b := CoupledGumbel(42, 3, 7)
	c := CoupledGumbel(42, 4, 7)
	if a != b {
		t.Fatalf("same key produced %v and %v", a, b)
	}
	if a == c {
		t.Fatalf("position did not change the noise: %v", a)
	}
	if math.IsNaN(float64(a)) || math.IsInf(float64(a), 0) {
		t.Fatalf("gumbel not finite: %v", a)
	}
}

func TestCoupledDeviceMatchesHost(t *testing.T) {
	skipIfNoMLX(t)
	tokens := []int32{0, 1, 7, 100, 32000}
	ids := mlx.FromValues(tokens, 1, len(tokens))
	pos := mlx.FromValues([]int32{3}, 1, 1)
	noise := gumbelFromIDs(ids, pos, 42)
	mlx.Eval(noise)
	got := noise.Floats()
	if len(got) != len(tokens) {
		t.Fatalf("noise len %d, want %d", len(got), len(tokens))
	}
	for i, id := range tokens {
		want := CoupledGumbel(42, 3, uint32(id))
		if math.Abs(float64(got[i]-want)) > 1e-4 {
			t.Fatalf("token %d device %v host %v", id, got[i], want)
		}
	}
}

func TestCoupledTokensMatchHostArgmax(t *testing.T) {
	skipIfNoMLX(t)
	probs := []float32{0.05, 0.15, 0.5, 0.3}
	dist := Distribution{Probs: mlx.FromValues(probs, 1, len(probs))}
	const seed uint32 = 7
	const position = 2
	token := dist.CoupledTokens(uint64(seed), position)
	mlx.Eval(token)
	got := token.Int()

	best := 0
	bestScore := float32(math.Inf(-1))
	for i, p := range probs {
		score := float32(math.Log(float64(p))) + CoupledGumbel(seed, position, uint32(i))
		if score > bestScore {
			bestScore = score
			best = i
		}
	}
	if got != best {
		t.Fatalf("coupled token %d, host argmax %d", got, best)
	}
}
