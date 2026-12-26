package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsMaionCoder(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":            "maion-coder",
		"maion-coder.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{999, 128, 8}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{2048, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("latent layer: %v", err)
	}
}
