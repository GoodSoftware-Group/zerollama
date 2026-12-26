package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsGraniteDense(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":        "granite",
		"granite.feed_forward_length": uint32(4096),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 4096 {
		t.Fatalf("ceiling: got %d want 4096", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4096 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 0
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}

func TestNeuronFeedForwardChannelsMinicpmDense(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":        "minicpm",
		"minicpm.feed_forward_length": uint32(4096),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 4096 {
		t.Fatalf("ceiling: got %d want 4096", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4096 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 0
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert: %v", err)
	}
}

func TestNeuronFeedForwardChannelsGraniteRouted(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture": "granite",
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1024, 2048, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{2048, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	e := 0
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 1024 {
		t.Fatalf("expert: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 2048 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
}

func TestNeuronFeedForwardChannelsMinicpmRouted(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture": "minicpm",
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1024, 2048, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{2048, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	e := 0
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 1024 {
		t.Fatalf("expert: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 2048 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
}
