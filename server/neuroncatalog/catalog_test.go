package neuroncatalog

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestLookupAndSearch(t *testing.T) {
	ResetForTest()
	rec, ok, err := Lookup("qwen3-8b", "L9.N7601")
	if err != nil || !ok {
		t.Fatalf("lookup: ok=%v err=%v", ok, err)
	}
	if rec.Label != "becomes a pirate" || rec.PeakRaw != 16 || rec.Sign != 1 {
		t.Fatalf("%+v", rec)
	}
	child, ok, err := Lookup("qwen3-8b", "L26.N2117")
	if err != nil || !ok {
		t.Fatalf("child: ok=%v err=%v", ok, err)
	}
	if child.Sign != -1 || child.PeakRaw != -16 {
		t.Fatalf("child must be pushed down: %+v", child)
	}
	toast, ok, err := Lookup("qwen3-8b", "L9.N7441")
	if err != nil || !ok {
		t.Fatalf("toast: ok=%v err=%v", ok, err)
	}
	if toast.Sign != -1 || toast.PeakRaw >= 0 {
		t.Fatalf("toast must be pushed down: %+v", toast)
	}
	cat, ok, err := Lookup("qwen3-8b", "L10.N4140")
	if err != nil || !ok {
		t.Fatalf("cat: ok=%v err=%v", ok, err)
	}
	if cat.PeakRaw != -40 || cat.Sign != -1 {
		t.Fatalf("cat peak from playground.json: %+v", cat)
	}
	hits, err := Search("qwen3-8b", "pirate")
	if err != nil || len(hits) != 1 {
		t.Fatalf("search: %v %v", hits, err)
	}
}

func TestResolveFingerprint(t *testing.T) {
	ResetForTest()
	fp8 := Fingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLen: 4096, FeedForward: 12288}
	fp4 := Fingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLen: 2560, FeedForward: 9728}

	id := "L9.N7601"
	got, err := Resolve([]api.NeuronPushRequest{{ID: id}}, fp8)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Layer != 9 || got[0].N != 7601 || got[0].Raw != 16 {
		t.Fatalf("%+v", got)
	}

	if _, err := Resolve([]api.NeuronPushRequest{{ID: id}}, fp4); err == nil {
		t.Fatal("expected 4B fingerprint rejection")
	}

	layer, n := 9, 7601
	raw := float32(8)
	got, err = Resolve([]api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}}, fp4)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Raw != 8 || got[0].Label != "" {
		t.Fatalf("explicit raw on 4B: %+v", got)
	}

	badN := 20000
	if _, err := Resolve([]api.NeuronPushRequest{{Layer: &layer, N: &badN, Raw: &raw}}, fp8); err == nil {
		t.Fatal("expected n bounds error")
	}
}

func TestMeasuredSwitchOverridesSeed(t *testing.T) {
	ResetForTest()
	fp8 := Fingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLen: 4096, FeedForward: 12288}
	dir := t.TempDir()
	path := filepath.Join(dir, "measured.json")
	if err := WriteFile(path, "qwen3:8b", fp8, []Record{{
		Layer: 9, N: 7601, Sign: 1, Label: "calibrated pirate", PeakRaw: 12.5,
		WrittenLength: 5, Status: StatusSwitch, Span: "ahoy matey pirate",
	}}); err != nil {
		t.Fatal(err)
	}
	got, err := ResolveWithModelCatalog([]api.NeuronPushRequest{{ID: "L9.N7601"}}, fp8, path)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Raw != 12.5 || got[0].Label != "calibrated pirate" {
		t.Fatalf("%+v", got)
	}
}

func TestBlobDigestRoundTrip(t *testing.T) {
	ResetForTest()
	fp8 := Fingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLen: 4096, FeedForward: 12288}
	dir := t.TempDir()
	path := filepath.Join(dir, "measured.json")
	if err := WriteFile(path, "qwen3:8b", fp8, []Record{{
		Layer: 9, N: 7601, Sign: 1, Label: "pirate", PeakRaw: 12.5,
		Status: StatusSwitch, BlobDigest: "sha256-abc",
	}}); err != nil {
		t.Fatal(err)
	}
	recs, err := ParseFile(mustRead(t, path))
	if err != nil {
		t.Fatal(err)
	}
	if len(recs) != 1 || recs[0].BlobDigest != "sha256-abc" {
		t.Fatalf("%+v", recs)
	}
}

func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func TestMovesDoesNotResolve(t *testing.T) {
	ResetForTest()
	fp8 := Fingerprint{Architecture: "qwen3", BlockCount: 36, EmbeddingLen: 4096, FeedForward: 12288}
	dir := t.TempDir()
	path := filepath.Join(dir, "moves.json")
	// Only a moves row for an address not in the seed.
	if err := WriteFile(path, "qwen3:8b", fp8, []Record{{
		Layer: 1, N: 1, Sign: 1, Label: "noise", PeakRaw: 99, Status: StatusMoves,
	}}); err != nil {
		t.Fatal(err)
	}
	if _, err := ResolveWithModelCatalog([]api.NeuronPushRequest{{ID: "L1.N1"}}, fp8, path); err == nil {
		t.Fatal("moves row must not fill peak_raw")
	}
	// Seed pirate still resolves when moves file is attached.
	got, err := ResolveWithModelCatalog([]api.NeuronPushRequest{{ID: "L9.N7601"}}, fp8, path)
	if err != nil || len(got) != 1 || got[0].Raw != 16 {
		t.Fatalf("seed must remain: %v %+v", err, got)
	}
	_ = os.Remove(path)
}
