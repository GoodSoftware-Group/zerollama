package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsRWKV6(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":      "rwkv6",
		"rwkv6.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.channel_mix_value.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	noKV := fsggml.KV{"general.architecture": "rwkv6"}
	wide := []*fsggml.Tensor{
		{Name: "blk.0.channel_mix_value.weight", Shape: []uint64{16, 1024}},
		{Name: "blk.1.channel_mix_value.weight", Shape: []uint64{32, 1024}},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{999, 1024}},
	}
	if got := neuronFeedForwardChannels(noKV, wide); got != 32 {
		t.Fatalf("array ceiling: got %d want 32", got)
	}
	if got, err := neuronLayerChannelWidthFor(tensors, 0, nil, "rwkv6"); err != nil || got != 2048 {
		t.Fatalf("value: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing value: %v", err)
	}
}
