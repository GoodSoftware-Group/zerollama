package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsGrok(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "grok"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{1024, 512}},
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{3072, 512, 8}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 1024 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	e := 2
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 3072 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing down: %v", err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("missing exps: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}

func TestGrokDenseRequiresUp(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":            "grok",
		"general.alignment":               uint32(32),
		"grok.block_count":                uint32(1),
		"grok.embedding_length":           uint32(4),
		"grok.expert_count":               uint32(2),
		"grok.feed_forward_length":        uint32(4),
		"grok.expert_feed_forward_length": uint32(8),
	}
	down := []*fsggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 4, 4),
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
	}
	path := writeLlamaGGUF(t, kv, down)
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer, n, expert := 0, 0, 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "ffn_up") {
		t.Fatalf("down without up: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &expert, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	withUp := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 4, 4),
		f32Tensor("blk.0.ffn_up.weight", 4, 4),
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 2),
	})
	if err := applyNeuronOptions(&Model{ModelPath: withUp}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
}
