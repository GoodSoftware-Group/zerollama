package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsJamba(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "jamba"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1024, 1280}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{2048, 1280, 16}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 1024 {
		t.Fatalf("dense layer: got %d err %v", got, err)
	}
	e := 1
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on dense layer: %v", err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 2048 {
		t.Fatalf("routed layer: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
