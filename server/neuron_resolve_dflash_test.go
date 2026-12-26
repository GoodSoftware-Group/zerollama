package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsDflash(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":       "dflash",
		"dflash.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1024, 2048}},
		{Name: "fc.weight", Shape: []uint64{12288, 1024}},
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

	moe := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 1024, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{4096, 1024}},
		{Name: "fc.weight", Shape: []uint64{12288, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, moe); got != 4096 {
		t.Fatalf("dsv4 ceiling: got %d want 4096", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(moe, 0, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(moe, 0, &shared); err != nil || got != 4096 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(moe, 1, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("missing exps: %v", err)
	}
}
