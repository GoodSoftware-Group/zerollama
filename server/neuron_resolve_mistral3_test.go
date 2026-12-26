package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsMistral3(t *testing.T) {
	t.Parallel()
	denseKV := fsggml.KV{
		"general.architecture":         "mistral3",
		"mistral3.feed_forward_length": uint32(14336),
	}
	dense := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{14336, 5120}},
		{Name: "blk.0.ffn_up.weight", Shape: []uint64{5120, 28672}},
		{Name: "blk.0.ffn_norm_ada_down.weight", Shape: []uint64{5120, 9999}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{9999, 5120}},
	}
	if got := neuronFeedForwardChannels(denseKV, dense); got != 14336 {
		t.Fatalf("dense ceiling: got %d want 14336", got)
	}
	if got, err := neuronLayerChannelWidth(dense, 0, nil); err != nil || got != 14336 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(dense, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing down: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(dense[:3], 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared width: %v", err)
	}

	moeKV := fsggml.KV{
		"general.architecture":         "mistral3",
		"mistral3.feed_forward_length": uint32(14336),
	}
	moe := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 5120, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{9999, 5120}},
		{Name: "blk.0.ffn_up_exps.weight", Shape: []uint64{5120, 4096, 8}},
	}
	if got := neuronFeedForwardChannels(moeKV, moe); got != 2048 {
		t.Fatalf("routed ceiling: got %d want 2048", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(moe, 0, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(moe, 1, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("missing exps: %v", err)
	}
}
