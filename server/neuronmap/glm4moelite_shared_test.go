package neuronmap

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesGLM4MoeLiteSharedOK(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "glm4moelite",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  8,
		},
		Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 5}},
	}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert == nil || *got[0].Expert != api.ExpertShared || got[0].N != 5 {
		t.Fatalf("shared candidate: %+v", got)
	}
}

func TestResolveCandidatesGLM4MoeLiteDenseOK(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "glm4moelite",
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
