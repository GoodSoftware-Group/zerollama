package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsDeepseek41(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "deepseek41"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{3072, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	e := 2
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 1408 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 3072 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	noShared := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
	}
	if _, err := neuronLayerChannelWidth(noShared, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("missing shared: %v", err)
	}
}
