package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronLayerChannelWidthGemma4Assistant(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 1024}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{2048, 1024}},
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4096 {
		t.Fatalf("layer 0: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 2048 {
		t.Fatalf("layer 1: got %d err %v", got, err)
	}
	e := 0
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert address: %v", err)
	}
	pushes := []api.NeuronPush{{Layer: 1, N: 2048, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, pushes); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("n past layer width: %v", err)
	}
	kv := fsggml.KV{
		"general.architecture":                 "gemma4-assistant",
		"gemma4-assistant.feed_forward_length": uint32(4096),
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 4096 {
		t.Fatalf("ceiling: got %d want 4096", got)
	}
	narrow := fsggml.KV{
		"general.architecture":                 "gemma4-assistant",
		"gemma4-assistant.feed_forward_length": uint32(2048),
	}
	if got := neuronFeedForwardChannels(narrow, tensors); got != 4096 {
		t.Fatalf("wide layer ceiling: got %d want 4096", got)
	}
}
