package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsGraniteMoe(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "granitemoe"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 512, 32}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{3072, 512}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense: %v", err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 3072 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	noShared := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 512, 32}},
	}
	if _, err := neuronLayerChannelWidth(noShared, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("missing shared: %v", err)
	}
}

func TestGraniteMoeDenseFileUsesDown(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture": "granitemoe",
		"general.alignment":    uint32(32),
	}
	kv["granitemoe.block_count"] = uint32(2)
	kv["granitemoe.embedding_length"] = uint32(4)
	kv["granitemoe.feed_forward_length"] = uint32(4)
	path := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 4, 4),
		f32Tensor("blk.1.ffn_down.weight", 16, 4),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer, n := 0, 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, N: &n, Raw: &raw,
	}}}); err != nil {
		t.Fatal(err)
	}
	expert := 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("expert on dense file: %v", err)
	}
	wide := 6
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, N: &wide, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "ffn_down") {
		t.Fatalf("past the dense down: %v", err)
	}

	routed := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
		f32Tensor("blk.0.ffn_down_exps.weight", 8, 4),
	})
	m = &Model{ModelPath: routed}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "requires neurons[].expert") {
		t.Fatalf("routed file dense address: %v", err)
	}
}
