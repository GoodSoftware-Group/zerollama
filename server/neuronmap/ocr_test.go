package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesDeepseekOCR(t *testing.T) {
	t.Parallel()
	fp := neuroncatalog.Fingerprint{
		Architecture: "deepseekocr",
		BlockCount:   2,
		EmbeddingLen: 4,
		FeedForward:  8,
	}
	dense, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 0, N: 1}}})
	if err != nil {
		t.Fatal(err)
	}
	if len(dense) != 1 || dense[0].Expert != nil {
		t.Fatalf("lead dense: %+v", dense)
	}
	shared := api.ExpertShared
	got, err := resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 5}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != api.ExpertShared {
		t.Fatalf("shared: %+v", got)
	}
	e := 2
	got, err = resolveCandidates(MapOpts{Fingerprint: fp, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 3}}})
	if err != nil {
		t.Fatal(err)
	}
	if got[0].Expert == nil || *got[0].Expert != 2 {
		t.Fatalf("routed: %+v", got)
	}
}

func TestResolveCandidatesGLMOcrRejectsExpert(t *testing.T) {
	t.Parallel()
	e := 0
	opts := MapOpts{
		Fingerprint: neuroncatalog.Fingerprint{
			Architecture: "glmocr",
			BlockCount:   4,
			EmbeddingLen: 8,
			FeedForward:  16,
		},
		Candidates: []Candidate{{Layer: 0, Expert: &e, N: 1}},
	}
	if _, err := resolveCandidates(opts); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("glmocr expert: %v", err)
	}
	got, err := resolveCandidates(MapOpts{
		Fingerprint: opts.Fingerprint,
		Candidates:  []Candidate{{Layer: 0, N: 4}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Expert != nil || got[0].N != 4 {
		t.Fatalf("glmocr dense: %+v", got)
	}
}
