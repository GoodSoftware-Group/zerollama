package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsDeepseek2Max(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "deepseek2"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
		// Fused shared: n_ff_exp * expert_shared_count (2) = 2816.
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2816 {
		t.Fatalf("deepseek2 max including shexp: got %d want 2816", got)
	}
	// Lead layer is dense: blk.0.ffn_down_exps shortcut must not apply.
	noShexp := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
	}
	if got := neuronFeedForwardChannels(kv, noShexp); got != 4096 {
		t.Fatalf("deepseek2 dense wider than exps: got %d want 4096", got)
	}
}

func TestNeuronLayerChannelWidthDeepseek2Shared(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 1024}},
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
		t.Fatalf("lead dense: got %d err %v", got, err)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 1408 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 1, &shared); err != nil || got != 2816 {
		t.Fatalf("fused shexp: got %d err %v", got, err)
	}
	// Channel past n_ff_exp but inside fused shexp width is in range for shexp.
	pushes := []api.NeuronPush{{Layer: 1, Expert: &shared, N: 2000, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, pushes); err != nil {
		t.Fatalf("n inside fused shexp: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on lead layer: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense on MoE layer: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared on lead layer: %v", err)
	}
}
