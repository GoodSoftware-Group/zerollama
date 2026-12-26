package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsClef(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":     "clef",
		"clef.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{1024, 2048}},
		{Name: "blk.0.ssm_out.weight", Shape: []uint64{8192, 1024}},
		{Name: "dec.blk.0.ffn_down.weight", Shape: []uint64{9999, 512}},
		{Name: "decision.proj_memory.weight", Shape: []uint64{1024, 512}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
		t.Fatalf("ceiling: got %d want 2048", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("missing down: %v", err)
	}
}
