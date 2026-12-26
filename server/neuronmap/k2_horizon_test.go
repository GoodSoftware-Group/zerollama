package neuronmap

import (
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesK2Horizon(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "k2-horizon",
		BlockCount:   48,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 3 {
		t.Fatalf("dense: %+v", got)
	}
	e := 2
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 4}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != 2 {
		t.Fatalf("routed: %+v", got)
	}
	shared := api.ExpertShared
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 5}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != api.ExpertShared {
		t.Fatalf("shared: %+v", got)
	}
}
