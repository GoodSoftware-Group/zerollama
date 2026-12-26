package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsGraniteHybrid(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "granitehybrid"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{2048, 2048, 32}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{5120, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 5120 {
		t.Fatalf("ceiling: got %d want 5120", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4096 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 2
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on dense layer: %v", err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense on routed layer: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 1, &shared); err != nil || got != 5120 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	noShared := []*fsggml.Tensor{
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{2048, 2048, 32}},
	}
	if _, err := neuronLayerChannelWidth(noShared, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("missing shared: %v", err)
	}
}
