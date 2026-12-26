package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesQwen3MoeNoShared(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"qwen3moe", "qwen3vlmoe"} {
		fp := neuroncatalog.Fingerprint{
			Architecture: arch,
			BlockCount:   2,
			EmbeddingLen: 4,
			FeedForward:  8,
		}
		expert := 1
		got, err := resolveCandidates(MapOpts{
			Fingerprint: fp,
			Candidates:  []Candidate{{Layer: 0, Expert: &expert, N: 2}},
		})
		if err != nil {
			t.Fatalf("%s routed: %v", arch, err)
		}
		if len(got) != 1 || got[0].Expert == nil || *got[0].Expert != 1 {
			t.Fatalf("%s routed: %+v", arch, got)
		}
		shared := api.ExpertShared
		if _, err := resolveCandidates(MapOpts{
			Fingerprint: fp,
			Candidates:  []Candidate{{Layer: 0, Expert: &shared, N: 2}},
		}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
			t.Fatalf("%s shared: %v", arch, err)
		}
	}
}
