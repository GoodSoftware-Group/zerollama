package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsLFM2Decision(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":     "lfm2",
		"lfm2.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1024, 2048}},
		{Name: "blk.0.shortconv.conv.weight", Shape: []uint64{3, 1024}},
		{Name: "blk.4.ffn_down.weight", Shape: []uint64{3072, 1024}},
		{Name: "blk.4.ffn_up.weight", Shape: []uint64{1024, 3072}},
		{Name: "cls.weight", Shape: []uint64{1024, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	plain := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{9999, 1024, 8}},
	}
	if got := neuronFeedForwardChannels(kv, plain); got != 2048 {
		t.Fatalf("encoder ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
		t.Fatalf("encoder: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 4, nil); err != nil || got != 3072 {
		t.Fatalf("head: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing down: %v", err)
	}
}
