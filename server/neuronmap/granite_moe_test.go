package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesGraniteMoe(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "granitemoe",
		BlockCount:   32,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Layer: 1, Sample: 1}); err == nil || !strings.Contains(err.Error(), "requires --expert") {
		t.Fatalf("sample without expert: %v", err)
	}
	e := 3
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 2}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != 3 {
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
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, N: 1}}}); err == nil || !strings.Contains(err.Error(), "requires --expert") {
		t.Fatalf("dense: %v", err)
	}
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, FileDense: true, Candidates: []Candidate{{Layer: 1, N: 1}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert != nil || got[0].N != 1 {
		t.Fatalf("dense file: %+v", got)
	}
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileDense: true, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("dense file expert: %v", err)
	}
}
