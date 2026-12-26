package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestRouterSplitsDenseAndExpert(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"step35", "hy_v3", "mimo2", "jamba"} {
		t.Run(arch, func(t *testing.T) {
			t.Parallel()
			kv := fsggml.KV{
				"general.architecture": arch,
				"general.alignment":    uint32(32),
			}
			kv[arch+".block_count"] = uint32(1)
			kv[arch+".embedding_length"] = uint32(4)
			kv[arch+".expert_count"] = uint32(2)
			kv[arch+".feed_forward_length"] = uint32(8)
			kv[arch+".expert_feed_forward_length"] = uint32(8)
			raw := float32(1)
			layer, n, expert := 0, 0, 0
			both := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
				f32Tensor("blk.0.ffn_down.weight", 8, 4),
				f32Tensor("blk.0.ffn_gate_inp.weight", 4, 2),
				f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
			})
			mBoth := &Model{ModelPath: both}
			if err := applyNeuronOptions(mBoth, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "ffn_gate_inp") {
				t.Fatalf("dense on routed layer: %v", err)
			}
			if err := applyNeuronOptions(mBoth, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &expert, N: &n, Raw: &raw}}}); err != nil {
				t.Fatal(err)
			}
			dense := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
				f32Tensor("blk.0.ffn_down.weight", 8, 4),
				f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
			})
			mDense := &Model{ModelPath: dense}
			if err := applyNeuronOptions(mDense, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}}}); err != nil {
				t.Fatal(err)
			}
			if err := applyNeuronOptions(mDense, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no ffn_gate_inp") {
				t.Fatalf("expert on dense layer: %v", err)
			}
		})
	}
}
