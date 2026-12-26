package neuronatlas

import "testing"

func TestDigestFromModelLayers(t *testing.T) {
	if got := DigestFromModelLayers([]string{"sha256-aaa"}); got != "sha256-aaa" {
		t.Fatalf("single: got %q", got)
	}
	a := DigestFromModelLayers([]string{"sha256-a", "sha256-b"})
	b := DigestFromModelLayers([]string{"sha256-a", "sha256-b"})
	c := DigestFromModelLayers([]string{"sha256-b", "sha256-a"})
	if a == "" || a == "sha256-a" {
		t.Fatalf("split digest should hash shards, got %q", a)
	}
	if a != b {
		t.Fatalf("stable hash: %q vs %q", a, b)
	}
	if a == c {
		t.Fatalf("order matters: got same digest for reversed shards")
	}
	d1 := DigestFromModelLayers([]string{"sha256-q4"})
	d2 := DigestFromModelLayers([]string{"sha256-q8"})
	if d1 == d2 {
		t.Fatalf("different quants must differ")
	}
}
