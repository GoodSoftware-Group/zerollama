package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesGemma4AssistantDenseOK(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4-assistant",
			BlockCount:   4,
			EmbeddingLen: 8,
			FeedForward:  16,
		},
		Candidates: []Candidate{{Layer: 1, N: 3}},
	}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].Layer != 1 || got[0].N != 3 {
		t.Fatalf("dense candidate: %+v", got)
	}
}

func TestResolveCandidatesGemma4AssistantRejectsExpert(t *testing.T) {
	t.Parallel()
	e := 0
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4-assistant",
			BlockCount:   4,
			EmbeddingLen: 8,
			FeedForward:  16,
		},
		Candidates: []Candidate{{Layer: 0, Expert: &e, N: 1}},
	}
	_, err := resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("want expert rejected, got %v", err)
	}
}

func TestResolveCandidatesGemma4AssistantRejectsShared(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gemma4-assistant",
			BlockCount:   4,
			EmbeddingLen: 8,
			FeedForward:  16,
		},
		Candidates: []Candidate{{Layer: 0, Expert: &shared, N: 1}},
	}
	_, err := resolveCandidates(opts)
	if err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("want shared rejected, got %v", err)
	}
}
