package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesDeepseek41(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "deepseek41",
		BlockCount:   43,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 3}}}); err == nil || !strings.Contains(err.Error(), "requires --expert") {
		t.Fatalf("dense: %v", err)
	}
	e := 2
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, Expert: &e, N: 4}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != 2 {
		t.Fatalf("routed: %+v", got)
	}
	shared := api.ExpertShared
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, Expert: &shared, N: 5}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != api.ExpertShared {
		t.Fatalf("shared: %+v", got)
	}
}
