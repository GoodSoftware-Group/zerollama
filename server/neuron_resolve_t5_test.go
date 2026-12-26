package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsT5(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":   "t5",
		"t5.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "dec.blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "enc.blk.0.ffn_down.weight", Shape: []uint64{9999, 1024}},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	noKV := fsggml.KV{"general.architecture": "t5"}
	wide := []*fsggml.Tensor{
		{Name: "dec.blk.0.ffn_down.weight", Shape: []uint64{8, 1024}},
		{Name: "dec.blk.1.ffn_down.weight", Shape: []uint64{32, 1024}},
		{Name: "enc.blk.0.ffn_down.weight", Shape: []uint64{9999, 1024}},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4, 1024}},
	}
	if got := neuronFeedForwardChannels(noKV, wide); got != 32 {
		t.Fatalf("array ceiling: got %d want 32", got)
	}
	if got, err := neuronLayerChannelWidthFor(tensors, 0, nil, "t5"); err != nil || got != 2048 {
		t.Fatalf("decoder: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4 {
		t.Fatalf("unnamed arch: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidthFor(tensors, 1, nil, "t5"); err == nil || !strings.Contains(err.Error(), "dec.blk") {
		t.Fatalf("missing down: %v", err)
	}
}
