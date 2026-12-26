package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsMinimaxM2(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "minimax-m2"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{4096, 1024, 64}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 4096 {
		t.Fatalf("ceiling: got %d want 4096", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 4096 {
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
