package neuronmap

import (
	"context"
	"testing"

	"github.com/ollama/ollama/server/neuroncatalog"
)

type stubGen struct {
	steered map[string]string // prompt -> steered text; missing echoes baseline
	hits    int               // -1 unknown, 0 never, >0 selected
}

func (s *stubGen) Generate(_ context.Context, prompt string, layer int, expert *int, n int, raw float32) (string, int, error) {
	if layer < 0 || raw == 0 {
		return "baseline:" + prompt, -1, nil
	}
	if text, ok := s.steered[prompt]; ok {
		return text, s.hits, nil
	}
	return "baseline:" + prompt, s.hits, nil
}

func moeMapOpts(expert int) MapOpts {
	e := expert
	return MapOpts{
		Model:       "m",
		Fingerprint: neuroncatalog.Fingerprint{Architecture: "qwen3moe", BlockCount: 2, EmbeddingLen: 4, FeedForward: 4},
		ExpertNorms: map[int]map[int][]float32{0: {e: {1, 1, 1, 1}}},
		Prompts:     []string{"a", "b", "c", "d"},
		HeldOut:     2,
		Controls:    1,
		Candidates:  []Candidate{{Layer: 0, Expert: &e, N: 0}},
		Seed:        1,
	}
}

func TestCalibrateSkipsWhenHitsZero(t *testing.T) {
	opts := moeMapOpts(3)
	res, err := RunMap(context.Background(), &stubGen{hits: 0}, opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Rows) != 0 {
		t.Fatalf("zero hits must skip catalog rows, got %d", len(res.Rows))
	}
}

func TestCalibrateSkipsWhenHitsUnknownAndTextUnchanged(t *testing.T) {
	opts := moeMapOpts(1)
	res, err := RunMap(context.Background(), &stubGen{hits: -1}, opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Rows) != 0 {
		t.Fatalf("unchanged MoE text with unknown hits must skip, got %d", len(res.Rows))
	}
}

func TestCalibrateKeepsWhenHitsUnknownButTextMoves(t *testing.T) {
	e := 2
	opts := moeMapOpts(e)
	opts.Candidates = []Candidate{{Layer: 0, Expert: &e, N: 0}}
	gen := &stubGen{
		hits: -1,
		steered: map[string]string{
			"c": "moved-c",
			"d": "moved-d",
		},
	}
	res, err := RunMap(context.Background(), gen, opts)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Rows) != 1 {
		t.Fatalf("moved MoE text with unknown hits must keep a row, got %d", len(res.Rows))
	}
}
