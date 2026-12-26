package server

import (
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsHunyuanMoe(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "hunyuan-moe"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{1024, 1280, 16}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{2048, 1280}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
}
