package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestOptionalSharedRequiresTensor(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"clover_moe", "granitemoe"} {
		raw := float32(1)
		layer, n, wide, expert := 0, 1, 6, 0
		shared := api.ExpertShared

		kv := ggml.KV{
			"general.architecture": arch,
			"general.alignment":    uint32(32),
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(4)
		kv[arch+".feed_forward_length"] = uint32(4)
		routedOnly := writeLlamaGGUF(t, kv, []*ggml.Tensor{
			f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
		})
		m := &Model{ModelPath: routedOnly}
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
		}}}); err != nil {
			t.Fatalf("%s routed: %v", arch, err)
		}
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
		}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
			t.Fatalf("%s missing shared: %v", arch, err)
		}

		withShared := writeLlamaGGUF(t, kv, []*ggml.Tensor{
			f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
			f32Tensor("blk.0.ffn_down_shexp.weight", 4, 4),
		})
		m = &Model{ModelPath: withShared}
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
		}}}); err != nil {
			t.Fatalf("%s shared: %v", arch, err)
		}
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &shared, N: &wide, Raw: &raw,
		}}}); err != nil {
			t.Fatalf("%s catalog n: %v", arch, err)
		}
	}
}

func TestMoeRoutedExpertMustExist(t *testing.T) {
	t.Parallel()
	kv := ggml.KV{
		"general.architecture":           "clover_moe",
		"general.alignment":              uint32(32),
		"clover_moe.block_count":         uint32(3),
		"clover_moe.embedding_length":    uint32(4),
		"clover_moe.feed_forward_length": uint32(4),
	}
	path := writeLlamaGGUF(t, kv, []*ggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 4, 4, 2),
		f32Tensor3("blk.1.ffn_down_exps.weight", 16, 4, 2),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer0, layer2 := 0, 2
	n, wide := 1, 6
	expert := 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer0, Expert: &expert, N: &wide, Raw: &raw,
	}}}); err != nil {
		t.Fatalf("catalog n: %v", err)
	}
	past := 2
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer0, Expert: &past, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("expert past the down: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer2, Expert: &expert, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("missing down: %v", err)
	}
}
