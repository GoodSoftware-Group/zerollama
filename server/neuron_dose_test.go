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
	"github.com/ollama/ollama/server/neuronresidual"
)

func TestConvertNeuronDosesLength(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(4),
		"qwen3.feed_forward_length": uint32(2),
	}, []*ggml.Tensor{
		f32TensorFromData("blk.0.ffn_down.weight", 2, 4, []float32{
			3, 0,
			0, 4,
			0, 0,
			0, 0,
		}),
	})
	m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: "sha256-test"}
	dose := float32(6)
	got, err := convertNeuronDoses(m, []api.NeuronPush{{
		Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitLength, Mode: api.NeuronModeAdd,
	}})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 {
		t.Fatalf("%+v", got)
	}
	if math.Abs(float64(got[0].Raw-2)) > 1e-5 {
		t.Fatalf("raw=%v want 2 (6/3)", got[0].Raw)
	}
}

func TestConvertNeuronDosesResidualMissing(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(4),
		"qwen3.feed_forward_length": uint32(2),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 2, 4)})
	m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: "sha256-missing-median-xyz"}
	dose := float32(1)
	_, err := convertNeuronDoses(m, []api.NeuronPush{{
		Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitResidual,
	}})
	if err == nil {
		t.Fatal("want missing median error")
	}
}

func TestConvertNeuronDosesResidualDigestMismatch(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(4),
		"qwen3.feed_forward_length": uint32(2),
	}, []*ggml.Tensor{f32Tensor("blk.0.ffn_down.weight", 2, 4)})
	digest := "sha256-residual-mismatch-blob"
	medFile := residualMedianPath(digest)
	if err := neuronresidual.Write(medFile, "sha256-other-file", neuronresidual.DefaultCalibratePrompt, map[int]float32{0: 10}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Remove(medFile) })
	m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: digest}
	dose := float32(1)
	if _, err := convertNeuronDoses(m, []api.NeuronPush{{
		Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitResidual,
	}}); err == nil {
		t.Fatal("want digest mismatch")
	}
}

func TestConvertNeuronDosesResidualOK(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(4),
		"qwen3.feed_forward_length": uint32(2),
	}, []*ggml.Tensor{
		f32TensorFromData("blk.0.ffn_down.weight", 2, 4, []float32{
			2, 0,
			0, 0,
			0, 0,
			0, 0,
		}),
	})
	digest := "sha256-residual-ok-test"
	medFile := residualMedianPath(digest)
	if err := neuronresidual.Write(medFile, digest, neuronresidual.DefaultCalibratePrompt, map[int]float32{0: 10}); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Remove(medFile) })
	m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: digest}
	dose := float32(1)
	got, err := convertNeuronDoses(m, []api.NeuronPush{{
		Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitResidual,
	}})
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(got[0].Raw-5)) > 1e-5 {
		t.Fatalf("raw=%v want 5", got[0].Raw)
	}
}

func TestConvertNeuronDosesResidualGoEngines(t *testing.T) {
	t.Parallel()
	down := func() *ggml.Tensor {
		return f32TensorFromData("blk.0.ffn_down.weight", 2, 4, []float32{
			3, 0,
			0, 4,
			0, 0,
			0, 0,
		})
	}
	for _, arch := range []string{"bert", "nomic-bert"} {
		path := writeLlamaGGUF(t, ggml.KV{
			"general.architecture":        arch,
			"general.alignment":           uint32(32),
			arch + ".block_count":         uint32(1),
			arch + ".embedding_length":    uint32(4),
			arch + ".feed_forward_length": uint32(2),
		}, []*ggml.Tensor{down()})
		m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: "sha256-missing-median-" + arch}
		dose := float32(1)
		_, err := convertNeuronDoses(m, []api.NeuronPush{{
			Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitResidual,
		}})
		if err == nil || !strings.Contains(err.Error(), "calibrate-residual") {
			t.Fatalf("%s: %v", arch, err)
		}
	}
	for _, arch := range []string{"jina-bert-v2", "nomic-bert-moe", "mistral4", "deepseek2-ocr"} {
		path := writeLlamaGGUF(t, ggml.KV{
			"general.architecture":        arch,
			"general.alignment":           uint32(32),
			arch + ".block_count":         uint32(1),
			arch + ".embedding_length":    uint32(4),
			arch + ".feed_forward_length": uint32(2),
		}, []*ggml.Tensor{down()})
		m := &Model{ModelPath: path, ShortName: "t", WeightBlobDigest: "sha256-missing-median-" + arch}
		dose := float32(1)
		_, err := convertNeuronDoses(m, []api.NeuronPush{{
			Layer: 0, N: 0, Dose: &dose, DoseUnit: api.DoseUnitResidual,
		}})
		if err == nil || !strings.Contains(err.Error(), "not supported") {
			t.Fatalf("%s: %v", arch, err)
		}
	}
}

func TestColumnNormForPushUsesGraphTensor(t *testing.T) {
	t.Parallel()
	graph := []float32{
		3, 0,
		0, 0,
		0, 0,
		0, 0,
	}
	decoy := []float32{
		5, 0,
		0, 0,
		0, 0,
		0, 0,
	}
	cases := []struct {
		arch string
		name string
	}{
		{arch: "mamba", name: "blk.0.ssm_out.weight"},
		{arch: "mamba2", name: "blk.0.ssm_out.weight"},
		{arch: "rwkv6", name: "blk.0.channel_mix_value.weight"},
		{arch: "rwkv7", name: "blk.0.channel_mix_value.weight"},
		{arch: "t5", name: "dec.blk.0.ffn_down.weight"},
		{arch: "t5encoder", name: "enc.blk.0.ffn_down.weight"},
	}
	for _, tc := range cases {
		t.Run(tc.arch, func(t *testing.T) {
			path := writeLlamaGGUF(t, ggml.KV{
				"general.architecture": tc.arch,
				"general.alignment":    uint32(32),
			}, []*ggml.Tensor{
				f32TensorFromData(tc.name, 2, 4, graph),
				f32TensorFromData("blk.0.ffn_down.weight", 2, 4, decoy),
			})
			got, err := columnNormForPush(path, tc.arch, 0, nil, 0)
			if err != nil {
				t.Fatal(err)
			}
			if math.Abs(float64(got-3)) > 1e-5 {
				t.Fatalf("norm=%v want 3", got)
			}
		})
	}

	ffn := writeLlamaGGUF(t, ggml.KV{
		"general.architecture": "nemotron_h",
		"general.alignment":    uint32(32),
	}, []*ggml.Tensor{
		f32TensorFromData("blk.0.ffn_down.weight", 2, 4, graph),
		f32TensorFromData("blk.0.ssm_out.weight", 2, 4, []float32{9, 0, 0, 0, 0, 0, 0, 0}),
	})
	if got, err := columnNormForPush(ffn, "nemotron_h", 0, nil, 0); err != nil || math.Abs(float64(got-3)) > 1e-5 {
		t.Fatalf("ffn norm=%v err=%v", got, err)
	}
	recr := writeLlamaGGUF(t, ggml.KV{
		"general.architecture": "nemotron_h",
		"general.alignment":    uint32(32),
	}, []*ggml.Tensor{
		f32TensorFromData("blk.0.ssm_out.weight", 2, 4, []float32{4, 0, 0, 0, 0, 0, 0, 0}),
	})
	if got, err := columnNormForPush(recr, "nemotron_h", 0, nil, 0); err != nil || math.Abs(float64(got-4)) > 1e-5 {
		t.Fatalf("ssm norm=%v err=%v", got, err)
	}

	// A present down that is not a matrix must not be replaced by ssm_out.
	raw := make([]byte, 16)
	bad := writeLlamaGGUF(t, ggml.KV{
		"general.architecture": "nemotron_h_moe",
		"general.alignment":    uint32(32),
	}, []*ggml.Tensor{
		{
			Name:     "blk.0.ffn_down.weight",
			Kind:     uint32(ggml.TensorTypeF32),
			Shape:    []uint64{4},
			WriterTo: bytes.NewReader(raw),
		},
		f32TensorFromData("blk.0.ssm_out.weight", 2, 4, []float32{9, 0, 0, 0, 0, 0, 0, 0}),
	})
	if _, err := columnNormForPush(bad, "nemotron_h_moe", 0, nil, 0); err == nil || !strings.Contains(err.Error(), "2D") {
		t.Fatalf("bad down err=%v", err)
	}
}

func TestCoalesceNeuronPushes(t *testing.T) {
	t.Parallel()
	d1, d2 := float32(1), float32(2)
	got := coalesceNeuronPushes([]api.NeuronPush{
		{Layer: 0, N: 1, Raw: 3, Mode: api.NeuronModeAdd},
		{Layer: 0, N: 1, Raw: 4, Mode: api.NeuronModeAdd, Dose: &d1},
		{Layer: 0, N: 2, Raw: 2, Mode: api.NeuronModeMul, Dose: &d1},
		{Layer: 0, N: 2, Raw: 3, Mode: api.NeuronModeMul, Dose: &d2},
	})
	if len(got) != 2 {
		t.Fatalf("%+v", got)
	}
	var add, mul api.NeuronPush
	for _, p := range got {
		if p.IsMul() {
			mul = p
		} else {
			add = p
		}
	}
	if add.Raw != 7 {
		t.Fatalf("add sum=%v", add.Raw)
	}
	if mul.Raw != 6 {
		t.Fatalf("mul product=%v", mul.Raw)
	}
}

func f32TensorFromData(name string, ne0, ne1 int, data []float32) *ggml.Tensor {
	if len(data) != ne0*ne1 {
		panic("bad data len")
	}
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
