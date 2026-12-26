package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsDeepseekOCRMax(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "deepseekocr"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 1024, 64}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 1024}},
		{Name: "v.blk.0.mlp.ffn_down.weight", Shape: []uint64{9999, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2816 {
		t.Fatalf("deepseekocr ceiling: got %d want 2816", got)
	}
	e := 1
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on lead layer: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 1, &shared); err != nil || got != 2816 {
		t.Fatalf("shexp: got %d err %v", got, err)
	}
}

func TestNeuronLayerChannelWidthGLMOcr(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4608, 1536}},
		{Name: "v.blk.0.ffn_down.weight", Shape: []uint64{99, 16}},
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4608 {
		t.Fatalf("glmocr text down: got %d err %v", got, err)
	}
}
