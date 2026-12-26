package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsLFM2MoeMax(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "lfm2moe"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 32}},
		{Name: "v.blk.0.ffn_down.weight", Shape: []uint64{9999, 16}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	wide := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{4096, 1024, 32}},
	}
	if got := neuronFeedForwardChannels(kv, wide); got != 4096 {
		t.Fatalf("expert wider: got %d want 4096", got)
	}
	e := 1
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on lead: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
