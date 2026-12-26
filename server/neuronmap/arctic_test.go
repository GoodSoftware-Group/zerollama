package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesArctic(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "arctic",
		BlockCount:   35,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	dense, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 2}}})
	if err != nil {
		t.Fatal(err)
	}
	if dense[0].Expert != nil || dense[0].N != 2 {
		t.Fatalf("dense: %+v", dense)
	}
	e := 4
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 2, Expert: &e, N: 1}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != 4 {
		t.Fatalf("routed: %+v", got)
	}
	shared := api.ExpertShared
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 2, Expert: &shared, N: 1}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
