package server

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/llm"
)

func writeLlamaGGUF(t *testing.T, kv ggml.KV, tensors []*ggml.Tensor) string {
	t.Helper()
	w, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := ggml.WriteGGUF(w, kv, tensors); err != nil {
		t.Fatal(err)
	}
	name := w.Name()
	w.Close()
	return name
}

func f32Tensor(name string, ne0, ne1 int) *ggml.Tensor {
	data := make([]float32, ne0*ne1)
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return &ggml.Tensor{
		Name:     name,
		Kind:     uint32(ggml.TensorTypeF32),
		Shape:    []uint64{uint64(ne0), uint64(ne1)},
		WriterTo: bytes.NewReader(raw),
	}
}

func TestDenseLlamaSteerable(t *testing.T) {
	densePath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "llama",
		"general.alignment":         uint32(32),
		"llama.expert_count":        uint32(0),
		"llama.embedding_length":    uint32(4),
		"llama.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	f, err := llm.LoadModelMetadata(densePath)
	if err != nil {
		t.Fatal(err)
	}
	if !denseLlamaSteerable(f) {
		t.Fatal("dense llama should be steerable")
	}

	expsPath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":   "llama",
		"general.alignment":      uint32(32),
		"llama.expert_count":     uint32(0),
		"llama.embedding_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 8, 4),
		f32Tensor("blk.0.ffn_gate_exps.weight", 8, 4),
	})
	f, err = llm.LoadModelMetadata(expsPath)
	if err != nil {
		t.Fatal(err)
	}
	if denseLlamaSteerable(f) {
		t.Fatal("ffn_gate_exps must refuse")
	}

	gate0Path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":   "llama",
		"general.alignment":      uint32(32),
		"llama.embedding_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ffn_down.weight", 8, 4),
		f32Tensor("blk.0.ffn_gate.0.weight", 8, 4),
	})
	f, err = llm.LoadModelMetadata(gate0Path)
	if err != nil {
		t.Fatal(err)
	}
	if denseLlamaSteerable(f) {
		t.Fatal("ffn_gate.0 must refuse")
	}

	countPath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":   "llama",
		"general.alignment":      uint32(32),
		"llama.expert_count":     uint32(8),
		"llama.embedding_length": uint32(4),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	f, err = llm.LoadModelMetadata(countPath)
	if err != nil {
		t.Fatal(err)
	}
	if denseLlamaSteerable(f) {
		t.Fatal("expert_count > 0 must refuse")
	}
}

func TestLlamaEmbedSteerable(t *testing.T) {
	densePath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":            "llama-embed",
		"general.alignment":               uint32(32),
		"llama-embed.expert_count":        uint32(0),
		"llama-embed.embedding_length":    uint32(4),
		"llama-embed.feed_forward_length": uint32(8),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	f, err := llm.LoadModelMetadata(densePath)
	if err != nil {
		t.Fatal(err)
	}
	if !denseLlamaSteerable(f) || expertLlamaSteerable(f) {
		t.Fatalf("dense: dense %v expert %v", denseLlamaSteerable(f), expertLlamaSteerable(f))
	}

	countPath := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":         "llama-embed",
		"general.alignment":            uint32(32),
		"llama-embed.expert_count":     uint32(8),
		"llama-embed.embedding_length": uint32(4),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 8, 4)})
	f, err = llm.LoadModelMetadata(countPath)
	if err != nil {
		t.Fatal(err)
	}
	if denseLlamaSteerable(f) || !expertLlamaSteerable(f) {
		t.Fatalf("experts: dense %v expert %v", denseLlamaSteerable(f), expertLlamaSteerable(f))
	}
}

func TestLlamaExpertRejectsSharedAddress(t *testing.T) {
	t.Parallel()
	for _, arch := range []string{"llama", "llama-embed"} {
		kv := ggml.KV{
			"general.architecture": arch,
			"general.alignment":    uint32(32),
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(4)
		kv[arch+".feed_forward_length"] = uint32(8)
		kv[arch+".expert_count"] = uint32(4)
		path := writeLlamaGGUF(t, kv, []*ggml.Tensor{
			f32Tensor3("blk.0.ffn_down_exps.weight", 8, 4, 4),
		})
		m := &Model{ModelPath: path}
		raw := float32(1)
		layer, n, expert := 0, 1, 0
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &expert, N: &n, Raw: &raw,
		}}}); err != nil {
			t.Fatalf("%s routed: %v", arch, err)
		}
		shared := api.ExpertShared
		if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{
			Layer: &layer, Expert: &shared, N: &n, Raw: &raw,
		}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
			t.Fatalf("%s shared: %v", arch, err)
		}
	}
}
