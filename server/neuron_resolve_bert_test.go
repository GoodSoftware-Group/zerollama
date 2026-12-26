package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsBertFamily(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3"} {
		kv := fsggml.KV{"general.architecture": arch}
		kv[arch+".feed_forward_length"] = uint32(2048)
		tensors := []*fsggml.Tensor{
			{Name: "blk.0.ffn_down.weight", Shape: []uint64{2048, 1024}},
		}
		if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
			t.Fatalf("%s ceiling: got %d want 2048", arch, got)
		}
		if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 2048 {
			t.Fatalf("%s dense: got %d err %v", arch, got, err)
		}
		if _, err := neuronLayerChannelWidth(tensors, 1, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
			t.Fatalf("%s missing down: %v", arch, err)
		}
	}
}
