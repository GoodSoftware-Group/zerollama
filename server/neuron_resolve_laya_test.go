package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsLaya(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":     "laya",
		"laya.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{1024, 8192}},
		{Name: "laya.head.0.ffn_down.weight", Shape: []uint64{4096, 1024}},
		{Name: "laya.scorer.fc2.weight", Shape: []uint64{1024, 1}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing down: %v", err)
	}
}
