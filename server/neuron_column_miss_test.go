package server

import (
	"fmt"
	"testing"

	"github.com/ollama/ollama/api"
)

func TestColumnNormMissingAddress(t *testing.T) {
	t.Parallel()
	missing := fmt.Errorf("tensor %q not found in model.gguf", "blk.1.ffn_down.weight")
	for _, arch := range []string{"nemotron_h", "nemotron_h_moe", "deci", "maion-coder", "kokoro", "hrm_text", "kimi-k3", "kimi-k31", "zonos3"} {
		kind, ok := columnNormMissingAddress(arch, false, nil, missing)
		if !ok || kind != "dense ffn_down" {
			t.Fatalf("%s: got %q ok=%v", arch, kind, ok)
		}
	}
	sharedKimi := api.ExpertShared
	kind, ok := columnNormMissingAddress("kimi-k3", false, &sharedKimi, missing)
	if !ok || kind != "ffn_down_shexp" {
		t.Fatalf("kimi shared: got %q ok=%v", kind, ok)
	}
	e := 0
	kind, ok = columnNormMissingAddress("nemotron_h_moe", false, &e, missing)
	if !ok || kind != "ffn_down_exps" {
		t.Fatalf("expert on an attention block: got %q ok=%v", kind, ok)
	}
	shared := api.ExpertShared
	kind, ok = columnNormMissingAddress("deepseek2", true, &shared, missing)
	if !ok || kind != "ffn_down_shexp" {
		t.Fatalf("mixed shared: got %q ok=%v", kind, ok)
	}
	for _, arch := range []string{"clover_moe", "granitemoe"} {
		kind, ok = columnNormMissingAddress(arch, false, &shared, missing)
		if !ok || kind != "ffn_down_shexp" {
			t.Fatalf("%s shared: got %q ok=%v", arch, kind, ok)
		}
		routed := 0
		if _, ok := columnNormMissingAddress(arch, false, &routed, missing); ok {
			t.Fatalf("%s routed missing stays an internal error", arch)
		}
		if _, ok := columnNormMissingAddress(arch, false, nil, missing); ok {
			t.Fatalf("%s dense missing stays an internal error", arch)
		}
	}
	if _, ok := columnNormMissingAddress("qwen3", false, nil, missing); ok {
		t.Fatal("a missing dense down stays an internal error")
	}
	if _, ok := columnNormMissingAddress("nemotron_h", false, nil, fmt.Errorf("read tensor: short buffer")); ok {
		t.Fatal("an unreadable tensor stays an internal error")
	}
}
