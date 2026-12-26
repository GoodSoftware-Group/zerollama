package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsCloverMoe(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "clover_moe"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1024, 512, 32}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{2048, 512, 32}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{3072, 512}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 1024 {
		t.Fatalf("layer 0: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 2048 {
		t.Fatalf("layer 1: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 3072 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	noShared := []*fsggml.Tensor{
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{2048, 512, 32}},
	}
	if _, err := neuronLayerChannelWidth(noShared, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("missing shared: %v", err)
	}
}
