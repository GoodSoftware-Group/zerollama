package ggml

import (
	"math"
	"testing"

	"github.com/ollama/ollama/ml"
)

func TestGatherMatrixColumnF32Identity(t *testing.T) {
	ctx := setup(t)
	const ne0, ne1, n = 4, 3, 2
	data := make([]float32, ne0*ne1)
	for e := 0; e < ne1; e++ {
		for i := 0; i < ne0; i++ {
			data[e*ne0+i] = float32(e*ne0 + i)
		}
	}
	ten := ctx.FromFloats(data, ne0, ne1)
	got, err := GatherMatrixColumn(ten, n)
	if err != nil {
		t.Fatal(err)
	}
	want := []float32{2, 6, 10}
	if len(got) != len(want) {
		t.Fatalf("len=%d got=%v", len(got), got)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("got %v want %v", got, want)
		}
	}

	raw := float32(16)
	h := []float32{0.1, 0.2, 0.3, 0.4}
	down := func(act []float32) []float32 {
		out := make([]float32, ne1)
		for e := 0; e < ne1; e++ {
			var s float32
			for i := 0; i < ne0; i++ {
				s += data[e*ne0+i] * act[i]
			}
			out[e] = s
		}
		return out
	}
	boosted := append([]float32(nil), h...)
	boosted[n] += raw
	a, b := down(boosted), down(h)
	for i := range got {
		delta := a[i] - b[i]
		if math.Abs(float64(delta-raw*got[i])) > 1e-4 {
			t.Fatalf("identity fail at %d: delta=%v raw*col=%v", i, delta, raw*got[i])
		}
	}
}

func TestNeuronSteerApplyUniform(t *testing.T) {
	// Pure residual add helper covered via model.NeuronSteerState in model package;
	// keep a smoke that Gather rejects OOB.
	ctx := setup(t)
	ten := ctx.FromFloats([]float32{1, 2, 3, 4}, 2, 2)
	if _, err := GatherMatrixColumn(ten, 2); err == nil {
		t.Fatal("expected OOB error")
	}
	_ = ml.DTypeF32
}
