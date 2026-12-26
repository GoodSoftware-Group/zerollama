package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesGemmaEmbedding2(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "gemma-embedding2",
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
