package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesRejectsGptossShared(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "gptoss",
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
	e := 0
	opts.Expert = &e
	opts.Candidates = []Candidate{{Layer: 0, Expert: &e, N: 0}}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert == nil || *got[0].Expert != 0 {
		t.Fatalf("got %+v", got)
	}
}
