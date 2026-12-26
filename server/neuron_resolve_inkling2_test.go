package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsInkling2(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "inkling2"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{2048, 1024, 32}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 0, &e); err != nil || got != 2048 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("dense: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 0, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
}

func TestInkling2LayerWidthCeiling(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{4, 4, 2}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{8, 4, 2}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{32, 4}},
	}
	kv := fsggml.KV{"general.architecture": "inkling2"}
	kv["inkling2.expert_feed_forward_length"] = uint32(4)
	if got := neuronFeedForwardChannels(kv, tensors); got != 8 {
		t.Fatalf("ceiling: got %d want 8", got)
	}

	raw := float32(1)
	layer, n, past, expert := 1, 6, 8, 0
	shared := api.ExpertShared
	fileKV := fsggml.KV{
		"general.architecture": "inkling2",
		"general.alignment":    uint32(32),
	}
	fileKV["inkling2.block_count"] = uint32(2)
	fileKV["inkling2.embedding_length"] = uint32(4)
	fileKV["inkling2.expert_feed_forward_length"] = uint32(4)
	path := writeLlamaGGUF(t, fileKV, []*fsggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 4, 4, 2),
		f32Tensor3("blk.1.ffn_down_exps.weight", 8, 4, 2),
	})
	m := &Model{ModelPath: path}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
	}}}); err != nil {
		t.Fatalf("later layer: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, Expert: &expert, N: &past, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("past widest: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
		Layer: &layer, N: &n, Raw: &raw,
	}}}); err == nil || !strings.Contains(err.Error(), "requires neurons[].expert") {
		t.Fatalf("dense: %v", err)
	}
}
