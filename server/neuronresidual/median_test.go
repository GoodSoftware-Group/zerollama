package neuronresidual

import (
	"math"
	"path/filepath"
	"testing"
)

func TestPathForDigest(t *testing.T) {
	got := PathForDigest("/models", "sha256-abc/def")
	if got != "/models/neuron-residuals/sha256-abc_def.json" {
		t.Fatalf("%q", got)
	}
	if PathForDigest("", "x") != "" || PathForDigest("/m", "") != "" {
		t.Fatal("empty inputs")
	}
}

func TestLoadForDigestMismatch(t *testing.T) {
	dir := t.TempDir()
	path := PathForDigest(dir, "sha256-want")
	if err := Write(path, "sha256-other", DefaultCalibratePrompt, map[int]float32{0: 1}); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadForDigest(path, "sha256-want"); err == nil {
		t.Fatal("want digest mismatch")
	}
	doc, err := LoadForDigest(path, "sha256-other")
	if err != nil || doc.Medians[0] != 1 {
		t.Fatalf("%v %+v", err, doc)
	}
}

func TestMedianL2FromRows(t *testing.T) {
	t.Parallel()
	// n_embd=2, n_tokens=3: token0=[3,4] L2=5 skipped; token1=[0,0]; token2=[6,8] L2=10 → median 5
	flat := []float32{3, 4, 0, 0, 6, 8}
	got, err := MedianL2FromRows(flat, 2, 3)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(got-5)) > 1e-5 {
		t.Fatalf("got %v want 5", got)
	}
	if _, err := MedianL2FromRows(flat, 2, 1); err == nil {
		t.Fatal("need ≥2 tokens")
	}
}

func TestWriteLoad(t *testing.T) {
	t.Parallel()
	path := filepath.Join(t.TempDir(), "m.json")
	if err := Write(path, "sha", DefaultCalibratePrompt, map[int]float32{0: 1.5, 2: 3}); err != nil {
		t.Fatal(err)
	}
	doc, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if doc.Medians[0] != 1.5 || doc.Medians[2] != 3 {
		t.Fatalf("%+v", doc.Medians)
	}
}
