package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesNemotronHDense(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "nemotron_h",
		BlockCount:   8,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 2, N: 4}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 4 {
		t.Fatalf("dense: %+v", got)
	}
	e := 0
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 2, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("expert: %v", err)
	}
}

func TestResolveCandidatesNemotronHMoe(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "nemotron_h_moe",
		BlockCount:   8,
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
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 1}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].Layer != 0 || got[0].N != 1 {
		t.Fatalf("recurrent: %+v", got)
	}
}
