package neuronmap

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesDeepseek2SharedOK(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "deepseek2",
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

func TestResolveCandidatesDeepseek2DenseOK(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "deepseek2",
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

func TestResolveCandidatesDeepseek2SampleWithoutExpert(t *testing.T) {
	t.Parallel()
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "deepseek2",
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  100,
		},
		Layer:  0,
		Sample: 3,
		Seed:   1,
		Norms:  map[int][]float32{0: {1, 2, 3, 4, 5}},
	}
	got, err := resolveCandidates(opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 3 {
		t.Fatalf("sample size: got %d", len(got))
	}
	for _, c := range got {
		if c.Expert != nil {
			t.Fatalf("lead sample should not stamp expert: %+v", c)
		}
		if c.N < 0 || c.N >= 5 {
			t.Fatalf("n %d outside layer width 5", c.N)
		}
	}
}
