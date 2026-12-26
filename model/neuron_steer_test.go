package model

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/input"
)

func TestApplyMoENilWeightsMeansUnweighted(t *testing.T) {
	// Llama 4 passes nil routingWeights so the residual is raw * column.
	// Document the contract: nil must not be treated as a missing required arg
	// that panics — ApplyMoE returns early when there are no pushes.
	var s NeuronSteerState
	out, err := s.ApplyMoE(nil, 0, nil, nil, nil, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if out != nil {
		t.Fatalf("empty steer + nil experts: got %v", out)
	}
	s.Set(map[int][]api.NeuronPush{0: {{Layer: 0, Expert: ptr(1), N: 0, Raw: 1}}})
	// No experts tensor → still a no-op return (nil experts guard).
	out, err = s.ApplyMoE(nil, 0, nil, nil, nil, 8, nil)
	if err != nil {
		t.Fatal(err)
	}
	if out != nil {
		t.Fatalf("nil experts: got %v", out)
	}
}

func ptr[T any](v T) *T { return &v }

func TestSharedBatchPushesOneSequence(t *testing.T) {
	bySeq := map[int][]api.NeuronPush{
		0: {{Layer: 1, N: 2, Raw: 2, Mode: api.NeuronModeMul}},
		1: {{Layer: 1, N: 2, Raw: 2, Mode: api.NeuronModeMul}},
	}
	got := sharedBatchPushes(bySeq)
	if len(got) != 1 || got[0].Raw != 2 {
		t.Fatalf("%+v", got)
	}
	// Two identical sequences must not double a mul factor when building one table.
	table := onesFloat32(4)
	for _, p := range sharedBatchPushes(bySeq) {
		table[p.N] *= p.Raw
	}
	if table[2] != 2 {
		t.Fatalf("factor=%v want 2 (not 4)", table[2])
	}
}

func TestNeuronSteerColumnCache(t *testing.T) {
	var s NeuronSteerState
	if s.ColumnCacheGet(1, 2) != nil {
		t.Fatal("expected miss")
	}
	s.ColumnCachePut(1, 2, []float32{1, 2, 3})
	got := s.ColumnCacheGet(1, 2)
	if len(got) != 3 || got[0] != 1 {
		t.Fatalf("%v", got)
	}
	s.Set(map[int][]api.NeuronPush{0: {{Layer: 1, N: 2, Raw: 16}}})
	if !s.Active() {
		t.Fatal("expected active")
	}
	s.Clear()
	if s.Active() {
		t.Fatal("expected clear")
	}
}

func TestSequenceIDsForHidden(t *testing.T) {
	full := input.Batch{Sequences: []int{3, 3, 7, 7}}
	got, err := sequenceIDsForHidden(full, 4)
	if err != nil {
		t.Fatal(err)
	}
	if got[0] != 3 || got[2] != 7 {
		t.Fatalf("%v", got)
	}

	// Last layer: two output rows are batch indexes 1 and 3 → seqs 3 and 7.
	sliced := input.Batch{
		Sequences:     []int{3, 3, 7, 7},
		OutputIndices: []int32{1, 3},
	}
	got, err = sequenceIDsForHidden(sliced, 2)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0] != 3 || got[1] != 7 {
		t.Fatalf("expected [3 7], got %v", got)
	}

	// Bug the audit caught: indexing Sequences[0..nOutputs) would yield [3 3].
	wrong := []int{sliced.Sequences[0], sliced.Sequences[1]}
	if wrong[0] == got[0] && wrong[1] == got[1] {
		t.Fatal("test setup bug: wrong mapping accidentally matches")
	}

	if _, err := sequenceIDsForHidden(input.Batch{Sequences: []int{1, 2}}, 1); err == nil {
		t.Fatal("expected mismatch error without OutputIndices")
	}
}
