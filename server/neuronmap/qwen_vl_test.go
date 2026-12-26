package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesQwenVLDense(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"qwen2vl", "qwen25vl", "qwen3vl"} {
		opts := MapOpts{
			Fingerprint: neuroncatalog.Fingerprint{
				Architecture: arch,
				BlockCount:   4,
				EmbeddingLen: 8,
				FeedForward:  16,
			},
			Candidates: []Candidate{{Layer: 1, N: 3}},
		}
		got, err := resolveCandidates(opts)
		if err != nil {
			t.Fatalf("%s: %v", arch, err)
		}
		if len(got) != 1 || got[0].Expert != nil || got[0].N != 3 {
			t.Fatalf("%s dense: %+v", arch, got)
		}
		e := 0
		opts.Candidates = []Candidate{{Layer: 1, Expert: &e, N: 3}}
		if _, err := resolveCandidates(opts); err == nil || !strings.Contains(err.Error(), "does not accept") {
			t.Fatalf("%s expert: %v", arch, err)
		}
	}
}

func TestResolveCandidatesQwen3VLMoeRequiresExpert(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "qwen3vlmoe",
			BlockCount:   4,
			EmbeddingLen: 8,
			FeedForward:  16,
		},
		Layer:  0,
		Sample: 1,
	}
	if _, err := resolveCandidates(opts); err == nil || !strings.Contains(err.Error(), "requires --expert") {
		t.Fatalf("sample without expert: %v", err)
	}
	e := 2
	opts.Candidates = []Candidate{{Layer: 0, Expert: &e, N: 4}}
	opts.Sample = 0
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert == nil || *got[0].Expert != 2 {
		t.Fatalf("routed: %+v", got)
	}
	shared := api.ExpertShared
	opts.Candidates = []Candidate{{Layer: 0, Expert: &shared, N: 1}}
	if _, err := resolveCandidates(opts); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
