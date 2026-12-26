package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsBeam(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "beam"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1024, 512}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{3072, 512, 16}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 1024 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 2
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on lead layer: %v", err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 3072 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense on routed layer: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
