package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsSmallthinker(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "smallthinker"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 1024, 32}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}
