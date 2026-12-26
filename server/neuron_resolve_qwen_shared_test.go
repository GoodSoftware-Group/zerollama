package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestQwenSharedDownCeiling(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"qwen2moe", "qwen35moe", "qwen3next"} {
		t.Run(arch, func(t *testing.T) {
			tensors := []*ggml.Tensor{
				{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{4, 4, 2}},
				{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{8, 4}},
				{Name: "blk.0.ssm_out.weight", Shape: []uint64{32, 4}},
			}
			kv := ggml.KV{"general.architecture": arch}
			kv[arch+".feed_forward_length"] = uint32(4)
			kv[arch+".expert_feed_forward_length"] = uint32(4)
			if got := neuronFeedForwardChannels(kv, tensors); got != 8 {
				t.Fatalf("ceiling: got %d want 8", got)
			}

			raw := float32(1)
			layer, n, past, expert := 0, 6, 8, 0
			shared := api.ExpertShared
			fileKV := ggml.KV{
				"general.architecture": arch,
				"general.alignment":    uint32(32),
			}
			fileKV[arch+".block_count"] = uint32(1)
			fileKV[arch+".embedding_length"] = uint32(4)
			fileKV[arch+".feed_forward_length"] = uint32(4)
			fileKV[arch+".expert_feed_forward_length"] = uint32(4)
			path := writeLlamaGGUF(t, fileKV, []*ggml.Tensor{
				f32Tensor3("blk.0.ffn_down_exps.weight", 4, 4, 2),
				f32Tensor("blk.0.ffn_down_shexp.weight", 8, 4),
			})
			m := &Model{ModelPath: path}
			if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
				Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
			}}}); err != nil {
				t.Fatalf("shared: %v", err)
			}
			if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
				Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
			}}}); err != nil {
				t.Fatalf("routed under the shared ceiling: %v", err)
			}
			if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
				Layer: &layer, Expert: &shared, N: &past, Raw: &raw,
			}}}); err == nil || !strings.Contains(err.Error(), "out of range") {
				t.Fatalf("past shared: %v", err)
			}
			if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
				Layer: &layer, N: &n, Raw: &raw,
			}}}); err == nil || !strings.Contains(err.Error(), "requires neurons[].expert") {
				t.Fatalf("dense: %v", err)
			}
		})
	}

	kv := ggml.KV{"general.architecture": "qwen3moe"}
	tensors := []*ggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{4, 4, 2}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{8, 4}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 4 {
		t.Fatalf("qwen3moe ceiling: got %d want 4", got)
	}
}
