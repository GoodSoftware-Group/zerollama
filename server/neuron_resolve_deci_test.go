package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronLayerChannelWidthDeci(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "deci"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1024, 1280}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{2048, 1280}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 1024 {
		t.Fatalf("narrow layer: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 2048 {
		t.Fatalf("wide layer: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 2, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("ffn-free layer: %v", err)
	}
}
