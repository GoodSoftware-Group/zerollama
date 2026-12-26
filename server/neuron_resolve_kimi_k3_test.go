package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannelsKimiK3(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{
		"general.architecture":        "kimi-k3",
		"kimi-k3.feed_forward_length": uint32(2048),
	}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{999, 64, 8}},
		{Name: "blk.0.ffn_down_shexp.weight", Shape: []uint64{3072, 1024}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{2048, 1024}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 3072 {
		t.Fatalf("ceiling: got %d want 3072", got)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 2048 {
		t.Fatalf("dense: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(tensors, 0, &shared); err != nil || got != 3072 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("moe layer: %v", err)
	}
	latent := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{999, 64, 8}},
	}
	if got := neuronFeedForwardChannels(kv, latent); got != 2048 {
		t.Fatalf("latent ceiling: got %d want 2048", got)
	}
}

func TestKimiSharedRequiresGate(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"kimi-k3", "kimi-k31"} {
		t.Run(arch, func(t *testing.T) {
			t.Parallel()
			kv := fsggml.KV{
				"general.architecture": arch,
				"general.alignment":    uint32(32),
			}
			kv[arch+".block_count"] = uint32(1)
			kv[arch+".embedding_length"] = uint32(4)
			kv[arch+".feed_forward_length"] = uint32(8)
			downOnly := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
				f32Tensor("blk.0.ffn_down_shexp.weight", 8, 4),
			})
			raw := float32(1)
			layer, n := 0, 0
			shared := api.ExpertShared
			if err := applyNeuronOptions(&Model{ModelPath: downOnly}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &shared, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "ffn_gate_shexp") {
				t.Fatalf("down without gate: %v", err)
			}
			missing := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
				f32Tensor("blk.0.ffn_down.weight", 8, 4),
			})
			if err := applyNeuronOptions(&Model{ModelPath: missing}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &shared, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
				t.Fatalf("missing shexp: %v", err)
			}
			withGate := writeLlamaGGUF(t, kv, []*fsggml.Tensor{
				f32Tensor("blk.0.ffn_down_shexp.weight", 8, 4),
				f32Tensor("blk.0.ffn_gate_shexp.weight", 4, 8),
			})
			if err := applyNeuronOptions(&Model{ModelPath: withGate}, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &shared, N: &n, Raw: &raw}}}); err != nil {
				t.Fatal(err)
			}
		})
	}
}
