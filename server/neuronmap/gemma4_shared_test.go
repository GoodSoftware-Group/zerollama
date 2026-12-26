package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesRejectsGemma4Shared(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  4,
		},
		Expert:     &shared,
		Candidates: []Candidate{{Layer: 0, Expert: &shared, N: 0}},
	}
	_, err := resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("want no shared expert, got %v", err)
	}
}

func TestResolveCandidatesGemma4DenseOK(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  4,
		},
		Candidates: []Candidate{{Layer: 0, N: 1}},
	}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 1 {
		t.Fatalf("dense candidate: %+v", got)
	}
}

func TestResolveCandidatesGemma4SampleUsesLayerNorms(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  100, // catalog ceiling
		},
		Layer:  0,
		Sample: 3,
		Seed:   1,
		Norms:  map[int][]float32{0: {1, 2, 3, 4, 5}}, // layer width 5
	}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("sample size: got %d", len(got))
	}
	for _, c := range got {
		if c.N < 0 || c.N >= 5 {
			t.Fatalf("n %d outside layer width 5 (must not use ceiling 100)", c.N)
		}
		if c.Expert != nil {
			t.Fatalf("dense sample should not stamp expert: %+v", c)
		}
	}
}

func TestResolveCandidatesGemma4RejectsPastLayerWidth(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  100,
		},
		Norms:      map[int][]float32{0: {1, 2, 3, 4, 5}},
		Candidates: []Candidate{{Layer: 0, N: 50}},
	}
	_, err := resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("want per-layer reject, got %v", err)
	}
}
