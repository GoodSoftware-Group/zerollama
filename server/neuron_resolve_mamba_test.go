package server

import (
	"strings"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsMamba(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"mamba", "mamba2"} {
		t.Run(arch, func(t *testing.T) {
			kv := fsggml.KV{
				"general.architecture":   arch,
				arch + ".ssm.inner_size": uint32(1536),
			}
			if got := neuronFeedForwardChannels(kv, nil); got != 1536 {
				t.Fatalf("kv ceiling: got %d want 1536", got)
			}
			tensors := []*fsggml.Tensor{
				{Name: "blk.0.ssm_out.weight", Shape: []uint64{2048, 1024}},
				{Name: "blk.0.ffn_down.weight", Shape: []uint64{4, 1024}},
			}
			if got := neuronFeedForwardChannels(kv, tensors); got != 2048 {
				t.Fatalf("tensor ceiling: got %d want 2048", got)
			}
			if got, err := neuronLayerChannelWidthFor(tensors, 0, nil, arch); err != nil || got != 2048 {
				t.Fatalf("out: got %d err %v", got, err)
			}
			if _, err := neuronLayerChannelWidthFor(tensors, 1, nil, arch); err == nil || !strings.Contains(err.Error(), "ssm_out") {
				t.Fatalf("missing out: %v", err)
			}
		})
	}
}
