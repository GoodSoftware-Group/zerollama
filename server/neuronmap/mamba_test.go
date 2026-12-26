package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesMamba(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"mamba", "mamba2"} {
		t.Run(arch, func(t *testing.T) {
			fp := neuroncatalog.Fingerprint{
				Architecture: arch,
				BlockCount:   8,
				EmbeddingLen: 8,
				FeedForward:  16,
			}
			got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, N: 2}}})
			if err != nil {
				t.Fatal(err)
			}
			if got[0].Expert != nil {
				t.Fatalf("dense: %+v", got)
			}
			e := 3
			if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
				t.Fatalf("expert: %v", err)
			}
			shared := api.ExpertShared
			if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
				t.Fatalf("shared: %v", err)
			}
		})
	}
}
