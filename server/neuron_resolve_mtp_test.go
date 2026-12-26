package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestMTPBlockIsNotAnAddress(t *testing.T) {
	t.Parallel()
	probe := f32Tensor("blk.1.nextn.eh_proj.weight", 4, 4)
	exps0 := f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2)
	exps1 := f32Tensor3("blk.1.ffn_down_exps.weight", 8, 4, 2)
	kv := ggml.KV{
		"general.architecture":                "qwen4exp",
		"general.alignment":                   uint32(32),
		"qwen4exp.block_count":                uint32(2),
		"qwen4exp.embedding_length":           uint32(4),
		"qwen4exp.expert_count":               uint32(2),
		"qwen4exp.expert_feed_forward_length": uint32(8),
		"qwen4exp.nextn_predict_layers":       uint32(1),
	}
	path := writeLlamaGGUF(t, kv, []*ggml.Tensor{exps0, exps1, probe})
	m := &Model{ModelPath: path}
	raw := float32(1)
	expert := 0
	n := 0
	layer0 := 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &expert, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	layer1 := 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "MTP") {
		t.Fatalf("mtp layer: %v", err)
	}

	bare := writeLlamaGGUF(t, kv, []*ggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
		f32Tensor3("blk.1.ffn_down_exps.weight", 8, 4, 2),
	})
	if err := applyNeuronOptions(&Model{ModelPath: bare}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, Expert: &expert, N: &n, Raw: &raw}}}); err != nil {
		t.Fatalf("bare nextn key: %v", err)
	}

	onlyKV := ggml.KV{
		"general.architecture":                "qwen4exp",
		"general.alignment":                   uint32(32),
		"qwen4exp.block_count":                uint32(1),
		"qwen4exp.embedding_length":           uint32(4),
		"qwen4exp.expert_count":               uint32(2),
		"qwen4exp.expert_feed_forward_length": uint32(8),
		"qwen4exp.nextn_predict_layers":       uint32(1),
	}
	only := writeLlamaGGUF(t, onlyKV, []*ggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
		f32Tensor("blk.0.nextn.eh_proj.weight", 4, 4),
	})
	if err := applyNeuronOptions(&Model{ModelPath: only}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "MTP") {
		t.Fatalf("mtp-only file: %v", err)
	}
}

func TestMTPSteerLayerLeavesGoAndAssistant(t *testing.T) {
	t.Parallel()
	probe := []*ggml.Tensor{{Name: "blk.1.nextn.eh_proj.weight"}}
	qwen := ggml.KV{
		"general.architecture":           "qwen3next",
		"qwen3next.block_count":          uint32(2),
		"qwen3next.nextn_predict_layers": uint32(1),
	}
	if mtpSteerLayer(qwen, probe, 1) {
		t.Fatal("qwen3next runs the block")
	}
	assistant := ggml.KV{
		"general.architecture":                  "gemma4-assistant",
		"gemma4-assistant.block_count":          uint32(2),
		"gemma4-assistant.nextn_predict_layers": uint32(1),
	}
	if mtpSteerLayer(assistant, probe, 1) {
		t.Fatal("assistant hooks the draft stack")
	}
	onlyProbe := []*ggml.Tensor{{Name: "blk.0.nextn.eh_proj.weight"}}
	only := ggml.KV{
		"general.architecture":           "qwen3next",
		"qwen3next.block_count":          uint32(1),
		"qwen3next.nextn_predict_layers": uint32(1),
	}
	if mtpSteerLayer(only, onlyProbe, 0) {
		t.Fatal("qwen3next runs an MTP-only file")
	}
	assistantOnly := ggml.KV{
		"general.architecture":                  "gemma4-assistant",
		"gemma4-assistant.block_count":          uint32(1),
		"gemma4-assistant.nextn_predict_layers": uint32(1),
	}
	if mtpSteerLayer(assistantOnly, onlyProbe, 0) {
		t.Fatal("assistant hooks an all-nextn draft stack")
	}
}
