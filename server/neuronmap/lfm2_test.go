package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesLFM2Dense(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "lfm2",
		BlockCount:   4,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, N: 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 3 {
		t.Fatalf("dense: %+v", got)
	}
	e := 0
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("expert: %v", err)
	}
}

func TestResolveCandidatesLFM2Moe(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "lfm2moe",
		BlockCount:   4,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	dense, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 2}}})
	if err != nil {
		t.Fatal(err)
	}
	if dense[0].Expert != nil {
		t.Fatalf("lead dense: %+v", dense)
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
