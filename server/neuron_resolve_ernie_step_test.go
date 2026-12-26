package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestErnieInterleaveSkips(t *testing.T) {
	t.Parallel()
	kv := ggml.KV{
		"general.architecture":                   "ernie4_5-moe",
		"ernie4_5-moe.interleave_moe_layer_step": uint32(2),
		"ernie4_5-moe.leading_dense_block_count": uint32(1),
	}
	if ernieInterleaveSkips(kv, 0) {
		t.Fatal("dense lead stays an address")
	}
	if ernieInterleaveSkips(kv, 1) {
		t.Fatal("layer 1 is on step 2")
	}
	if !ernieInterleaveSkips(kv, 2) {
		t.Fatal("layer 2 is between MoE steps")
	}
	kv["ernie4_5-moe.interleave_moe_layer_step"] = uint32(1)
	if ernieInterleaveSkips(kv, 2) {
		t.Fatal("step 1 hooks every post-lead layer")
	}
	llama4 := ggml.KV{
		"general.architecture":             "llama4",
		"llama4.interleave_moe_layer_step": uint32(2),
		"llama4.leading_dense_block_count": uint32(0),
	}
	if ernieInterleaveSkips(llama4, 0) {
		t.Fatal("llama4 follows its own tensors")
	}
}

func TestErnieOffStepIsNotAnAddress(t *testing.T) {
	t.Parallel()
	kv := ggml.KV{
		"general.architecture":                    "ernie4_5-moe",
		"general.alignment":                       uint32(32),
		"ernie4_5-moe.block_count":                uint32(2),
		"ernie4_5-moe.embedding_length":           uint32(4),
		"ernie4_5-moe.feed_forward_length":        uint32(8),
		"ernie4_5-moe.expert_feed_forward_length": uint32(8),
		"ernie4_5-moe.interleave_moe_layer_step":  uint32(2),
	}
	path := writeLlamaGGUF(t, kv, []*ggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
		f32Tensor3("blk.1.ffn_down_exps.weight", 8, 4, 2),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	expert := 0
	n := 0
	layer0, layer1 := 0, 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer0, Expert: &expert, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "between MoE steps") {
		t.Fatalf("off-step expert: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer1, Expert: &expert, N: &n, Raw: &raw,
	}}}); err != nil {
		t.Fatalf("on-step expert: %v", err)
	}
}
