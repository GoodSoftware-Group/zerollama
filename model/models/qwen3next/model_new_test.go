package qwen3next

import (
	"slices"
	"strings"
	"testing"
)

func TestInferRecurrentLayersMixedKVArray(t *testing.T) {
	got, err := inferRecurrentLayers([]uint64{0, 2, 0, 2}, 4, 0)
	if err != nil {
		t.Fatalf("inferRecurrentLayers() error = %v", err)
	}

	want := []bool{true, false, true, false}
	if !slices.Equal(got, want) {
		t.Fatalf("inferRecurrentLayers() = %v, want %v", got, want)
	}
}

func TestInferRecurrentLayersScalarKVDefaultInterval(t *testing.T) {
	got, err := inferRecurrentLayers([]uint64{2, 2, 2, 2, 2, 2, 2, 2}, 8, 0)
	if err != nil {
		t.Fatalf("inferRecurrentLayers() error = %v", err)
	}

	want := []bool{true, true, true, false, true, true, true, false}
	if !slices.Equal(got, want) {
		t.Fatalf("inferRecurrentLayers() = %v, want %v", got, want)
	}
}

func TestInferRecurrentLayersScalarKVConfiguredInterval(t *testing.T) {
	got, err := inferRecurrentLayers([]uint64{2, 2, 2, 2, 2, 2}, 6, 3)
	if err != nil {
		t.Fatalf("inferRecurrentLayers() error = %v", err)
	}

	want := []bool{true, true, false, true, true, false}
	if !slices.Equal(got, want) {
		t.Fatalf("inferRecurrentLayers() = %v, want %v", got, want)
	}
}

func TestTrunkLayerCountDropsNextN(t *testing.T) {
	// qwen35 27B GGUF: block_count=65, nextn_predict_layers=1.
	// blk.64 is the draft block (attn_q/k/v + nextn.*), not a trunk GDN layer.
	if got := trunkLayerCount(65, 1); got != 64 {
		t.Fatalf("trunkLayerCount(65, 1) = %d, want 64", got)
	}
	if got := trunkLayerCount(64, 0); got != 64 {
		t.Fatalf("trunkLayerCount(64, 0) = %d, want 64", got)
	}
	if got := trunkLayerCount(4, 4); got != 4 {
		t.Fatalf("trunkLayerCount(4, 4) = %d, want 4", got)
	}
}

func TestInferRecurrentLayersQwen35TrunkExcludesNextN(t *testing.T) {
	// Scalar KV is expanded across block_count, including the NextN slot.
	// Interval 4 on the 64-layer trunk marks layer 63 full attention.
	// The same interval on all 65 blocks marks layer 64 recurrent, which
	// then fails Validate looking for attn_qkv.
	kv := make([]uint64, 65)
	for i := range kv {
		kv[i] = 4
	}
	trunk := trunkLayerCount(len(kv), 1)
	got, err := inferRecurrentLayers(kv[:trunk], trunk, 4)
	if err != nil {
		t.Fatalf("inferRecurrentLayers() error = %v", err)
	}
	if len(got) != 64 {
		t.Fatalf("len = %d, want 64", len(got))
	}
	if !got[60] || !got[61] || !got[62] || got[63] {
		t.Fatalf("layers 60..63 = %v %v %v %v, want recurrent, recurrent, recurrent, full", got[60], got[61], got[62], got[63])
	}

	withNextN, err := inferRecurrentLayers(kv, len(kv), 4)
	if err != nil {
		t.Fatalf("inferRecurrentLayers(nextn included) error = %v", err)
	}
	if !withNextN[64] {
		t.Fatal("interval over block_count marks the NextN block recurrent")
	}
}

func TestInferRecurrentLayersAllZeroRejects(t *testing.T) {
	_, err := inferRecurrentLayers([]uint64{0, 0, 0, 0}, 4, 0)
	if err == nil {
		t.Fatal("inferRecurrentLayers() expected error, got nil")
	}
	if !strings.Contains(err.Error(), "must include at least one non-zero value") {
		t.Fatalf("unexpected error = %v", err)
	}
}

func TestDefaultVHeadReordered(t *testing.T) {
	if !defaultVHeadReordered("qwen35") {
		t.Fatal("defaultVHeadReordered(qwen35) = false, want true")
	}
	if !defaultVHeadReordered("qwen35moe") {
		t.Fatal("defaultVHeadReordered(qwen35moe) = false, want true")
	}
	if defaultVHeadReordered("qwen3next") {
		t.Fatal("defaultVHeadReordered(qwen3next) = true, want false")
	}
}
