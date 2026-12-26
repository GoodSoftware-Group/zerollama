package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsKimiK31(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":         "kimi-k31",
		"kimi-k31.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{999, 64, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{3072, 1024}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{2048, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 3072 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("moe layer: %v", err)
	}
	latent := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{999, 64, 8}},
	}
	if got := neuronFeedForwardChannels(kv, latent); got != 2048 {
		t.Fatalf("latent ceiling: got %d want 2048", got)
	}
}
