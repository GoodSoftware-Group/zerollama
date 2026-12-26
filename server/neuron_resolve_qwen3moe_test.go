package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestQwen3MoeRejectsSharedAddress(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"qwen3moe", "qwen3vlmoe"} {
		kv := ggml.KV{
			"general.architecture": arch,
			"general.alignment":    uint32(32),
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(4)
		kv[arch+".feed_forward_length"] = uint32(8)
		path := writeLlamaGGUF(t, kv, []*ggml.Tensor{
			f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
		})
		m := &Model{ModelPath: path}
		raw := float32(1)
		layer, n, expert := 0, 1, 0
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
		}}}); err != nil {
			t.Fatalf("%s routed: %v", arch, err)
		}
		shared := api.ExpertShared
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
		}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
			t.Fatalf("%s shared: %v", arch, err)
		}
	}
}
