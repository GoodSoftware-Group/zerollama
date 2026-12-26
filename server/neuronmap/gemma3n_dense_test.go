package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesGemma3nRejectsExpert(t *testing.T) {
	t.Parallel()
	e := 0
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma3n",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  8,
		},
		Expert:     &e,
		Candidates: []Candidate{{Layer: 0, N: 1}},
	}
	_, err := resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "does not accept --expert") {
		t.Fatalf("want dense --expert reject, got %v", err)
	}

	opts.Expert = nil
	opts.Candidates = []Candidate{{Layer: 0, Expert: &e, N: 1}}
	_, err = resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "does not accept neurons[].expert") {
		t.Fatalf("want L.E.N reject, got %v", err)
	}
}

func TestResolveCandidatesGemma3nDenseOK(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma3n",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  8,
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
