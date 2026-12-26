package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesLlamaEmbed(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "llama-embed",
		BlockCount:   8,
		EmbeddingLen: 8,
		FeedForward:  16,
	}
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, N: 2}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 2 {
		t.Fatalf("dense: %+v", got)
	}
	e := 0
	if _, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("expert: %v", err)
	}
}

func TestResolveCandidatesLlamaRoutedFile(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	for _, arch := range []string{"llama", "llama-embed"} {
		fp := neuroncatalog.Fingerprint{
			Architecture: arch,
			BlockCount:   8,
			EmbeddingLen: 8,
			FeedForward:  16,
		}
		e := 0
		got, err := resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}})
		if err != nil {
			t.Fatal(err)
		}
		if got[0].Expert == nil || *got[0].Expert != 0 {
			t.Fatalf("%s routed: %+v", arch, got)
		}
		if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 1}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
			t.Fatalf("%s shared: %v", arch, err)
		}
		if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, N: 1}}}); err == nil || !strings.Contains(err.Error(), "requires --expert") {
			t.Fatalf("%s dense: %v", arch, err)
		}
		dense, routed := MapFileGates(arch, 0, 1)
		if dense || !routed {
			t.Fatalf("%s gates dense=%v routed=%v", arch, dense, routed)
		}
	}
	dense, routed := MapFileGates("granitemoe", 1, 0)
	if !dense || routed {
		t.Fatalf("granite gates dense=%v routed=%v", dense, routed)
	}
	dense, routed = MapFileGates("granitemoe", 1, 1)
	if dense || routed {
		t.Fatalf("granite mixed gates dense=%v routed=%v", dense, routed)
	}
	dense, routed = MapFileGates("llama", 1, 0)
	if dense || routed {
		t.Fatalf("llama dense gates dense=%v routed=%v", dense, routed)
	}
}
