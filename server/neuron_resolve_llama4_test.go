package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsLlama4Max(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "llama4"}
	// All-MoE (step 1): no dense ffn_down; shexp width equals routed width.
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{8192, 5120, 16}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{8192, 5120}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 8192 {
		t.Fatalf("llama4 all-MoE ceiling: got %d want 8192", got)
	}
	// Interleave with a wider dense MLP than expert width.
	mixed := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{16384, 5120}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{8192, 5120, 16}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{8192, 5120}},
	}
	if got := neuronFeedForwardChannels(kv, mixed); got != 16384 {
		t.Fatalf("llama4 dense wider than exps: got %d want 16384", got)
	}
}

func TestNeuronLayerChannelWidthLlama4Shared(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{16384, 5120}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{8192, 5120, 16}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{8192, 5120}},
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 16384 {
		t.Fatalf("dense interleave: got %d err %v", got, err)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 8192 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 1, &shared); err != nil || got != 8192 {
		t.Fatalf("shexp equals one expert: got %d err %v", got, err)
	}
	// Unlike DeepSeek fused shexp, n past n_ff_exp is out of range.
	pushes := []api.NeuronPush{{Layer: 1, Expert: &shared, N: 9000, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, pushes); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("n past shexp width: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on dense layer: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense on MoE layer: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared on dense layer: %v", err)
	}
}
