package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
)

// Dense gemma families refuse neurons[].expert; gemma3n shares that branch.
func TestGemmaDenseBranchRejectsExpert(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"gemma", "gemma2", "gemma3", "gemma3n"} {
		arch := arch
		t.Run(arch, func(t *testing.T) {
			t.Parallel()
			path := writeLlamaGGUF(t, ggml.KV{
				"general.architecture":              arch,
				"general.alignment":                 uint32(32),
				arch + ".block_count":               uint32(1),
				arch + ".embedding_length":          uint32(4),
				arch + ".feed_forward_length":       uint32(8),
			}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
			m := &Model{ModelPath: path}
			layer, e, n := 0, 0, 1
			raw := float32(1)
			opts := &api.Options{
				Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &e, N: &n, Raw: &raw}},
			}
			err := applyNeuronOptions(m, opts)
			if err == nil {
				t.Fatal("want expert address rejected")
			}
			if !strings.Contains(err.Error(), "does not accept neurons[].expert") {
				t.Fatalf("got %v", err)
			}
		})
	}
}

func TestGemma3nAcceptsDenseAddress(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":        "gemma3n",
		"general.alignment":           uint32(32),
		"gemma3n.block_count":         uint32(1),
		"gemma3n.embedding_length":    uint32(4),
		"gemma3n.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	m := &Model{ModelPath: path}
	layer, n := 0, 1
	raw := float32(1)
	opts := &api.Options{
		Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}},
	}
	if err := applyNeuronOptions(m, opts); err != nil {
		t.Fatal(err)
	}
	if len(opts.ResolvedNeurons) != 1 || opts.ResolvedNeurons[0].Expert != nil {
		t.Fatalf("resolved=%+v", opts.ResolvedNeurons)
	}
}

// KV feed_forward_length can exceed a layer's ffn_down shape[0]; request time
// must use the tensor, not the ceiling.
func TestGemma3nRejectsPastLayerWidth(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":        "gemma3n",
		"general.alignment":           uint32(32),
		"gemma3n.block_count":         uint32(1),
		"gemma3n.embedding_length":    uint32(4),
		"gemma3n.feed_forward_length": uint32(16),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	m := &Model{ModelPath: path}
	layer, n := 0, 10
	raw := float32(1)
	opts := &api.Options{
		Neurons: []api.NeuronPushRequest{{Layer: &layer, N: &n, Raw: &raw}},
	}
	err := applyNeuronOptions(m, opts)
	if err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("want per-layer reject, got %v", err)
	}
}
