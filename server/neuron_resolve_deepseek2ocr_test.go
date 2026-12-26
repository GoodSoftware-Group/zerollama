package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsDeepseek2OCR(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "deepseek2-ocr"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 1024}},
		{Name: "v.blk.0.mlp.ffn_down.weight", Shape: []uint64{9999, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2816 {
		t.Fatalf("ceiling: got %d want 2816", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 2
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on dense layer: %v", err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 1408 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense on routed layer: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 1, &shared); err != nil || got != 2816 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
}
