package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsZonos3(t *testing.T) {
	t.Parallel()
	kv := ggml.KV{"general.architecture": "zonos3"}
	tensors := []*ggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{16, 8}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{99, 2, 4}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 16 {
		t.Fatalf("ceiling: got %d want 16", got)
	}
	kv["zonos3.feed_forward_length"] = uint32(32)
	if got := neuronFeedForwardChannels(kv, tensors); got != 32 {
		t.Fatalf("scalar: got %d want 32", got)
	}
}

func TestZonos3DenseLeadIsAnAddress(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":       "zonos3",
		"general.alignment":          uint32(32),
		"zonos3.block_count":         uint32(2),
		"zonos3.embedding_length":    uint32(4),
		"zonos3.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 8, 4),
		f32Tensor3("blk.1.ffn_down_exps.weight", 16, 2, 2),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer0, layer1, n := 0, 1, 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("latent layer: %v", err)
	}
	expert := 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("expert: %v", err)
	}
}
