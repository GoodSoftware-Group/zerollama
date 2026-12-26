package server

import (
	"bytes"
	"encoding/binary"
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/fs/ggml"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func f32Tensor3(name string, ne0, ne1, ne2 int) *ggml.Tensor {
	n := ne0 * ne1 * ne2
	raw := make([]byte, n*4)
	for i := 0; i < n; i++ {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(0))
	}
	return &ggml.Tensor{
		Name:     name,
		Kind:     uint32(ggml.TensorTypeF32),
		Shape:    []uint64{uint64(ne0), uint64(ne1), uint64(ne2)},
		WriterTo: bytes.NewReader(raw),
	}
}

func TestNeuronLayerChannelWidthNemotronH(t *testing.T) {
	t.Parallel()
	dense := []*fsggml.Tensor{
		{Name: "blk.2.ffn_down.weight", Shape: []uint64{8192, 4096}},
	}
	kv := fsggml.KV{"general.architecture": "nemotron_h"}
	if got := neuronFeedForwardChannels(kv, dense); got != 8192 {
		t.Fatalf("dense ceiling: got %d", got)
	}
	if _, err := neuronLayerChannelWidth(dense, 0, nil); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("mamba layer: %v", err)
	}
	if got, err := neuronLayerChannelWidth(dense, 2, nil); err != nil || got != 8192 {
		t.Fatalf("ffn layer: got %d err %v", got, err)
	}

	moeKV := fsggml.KV{"general.architecture": "nemotron_h_moe"}
	moe := []*fsggml.Tensor{
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 512, 64}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 4096}},
	}
	if got := neuronFeedForwardChannels(moeKV, moe); got != 2816 {
		t.Fatalf("moe ceiling: got %d want 2816", got)
	}
	e := 2
	if got, err := neuronLayerChannelWidth(moe, 1, &e); err != nil || got != 1408 {
		t.Fatalf("routed: got %d err %v", got, err)
	}
	shared := api.ExpertShared
	if got, err := neuronLayerChannelWidth(moe, 1, &shared); err != nil || got != 2816 {
		t.Fatalf("shared: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(moe, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("mamba expert: %v", err)
	}

	recr := []*fsggml.Tensor{
		{Name: "blk.0.ssm_out.weight", Shape: []uint64{16384, 4096}},
		{Name: "blk.2.ffn_down.weight", Shape: []uint64{8192, 4096}},
	}
	if got := neuronFeedForwardChannels(kv, recr); got != 16384 {
		t.Fatalf("ssm ceiling: got %d want 16384", got)
	}
	if got, err := neuronLayerChannelWidthFor(recr, 0, nil, "nemotron_h"); err != nil || got != 16384 {
		t.Fatalf("ssm layer: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidthFor(recr, 2, nil, "nemotron_h"); err != nil || got != 8192 {
		t.Fatalf("ffn beside ssm: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidthFor(recr, 1, nil, "nemotron_h"); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("attention layer: %v", err)
	}

	moeRecr := []*fsggml.Tensor{
		{Name: "blk.0.ssm_out.weight", Shape: []uint64{4096, 4096}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{1408, 512, 64}},
		{Name: "blk.1.ffn_down_shexp.weight", Shape: []uint64{2816, 4096}},
	}
	if got := neuronFeedForwardChannels(moeKV, moeRecr); got != 4096 {
		t.Fatalf("moe ssm ceiling: got %d want 4096", got)
	}
	if got, err := neuronLayerChannelWidthFor(moeRecr, 0, nil, "nemotron_h_moe"); err != nil || got != 4096 {
		t.Fatalf("moe ssm: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidthFor(moeRecr, 0, &e, "nemotron_h_moe"); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on ssm: %v", err)
	}
}

func TestNemotronHAcceptsRecurrentAddress(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":           "nemotron_h",
		"general.alignment":              uint32(32),
		"nemotron_h.block_count":         uint32(4),
		"nemotron_h.embedding_length":    uint32(4),
		"nemotron_h.feed_forward_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ssm_out.weight", 8, 4),
		f32Tensor("blk.2.ffn_down.weight", 4, 4),
		f32Tensor("blk.3.ffn_down.weight", 16, 4),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer0, nOK := 0, 6
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, N: &nOK, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	layer2, nPastFFN := 2, 4
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer2, N: &nPastFFN, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "ffn_down") {
		t.Fatalf("ffn past width: %v", err)
	}
	nPastSSM := 10
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, N: &nPastSSM, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "ssm_out") {
		t.Fatalf("ssm past width: %v", err)
	}
	layer1 := 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, N: &nOK, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("attention: %v", err)
	}
	e := 0
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &e, N: &nOK, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
		t.Fatalf("dense expert: %v", err)
	}
}

func TestNemotronHMoeAcceptsRecurrentAddress(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":               "nemotron_h_moe",
		"general.alignment":                  uint32(32),
		"nemotron_h_moe.block_count":         uint32(2),
		"nemotron_h_moe.embedding_length":    uint32(4),
		"nemotron_h_moe.feed_forward_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ssm_out.weight", 8, 4),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer0, n := 0, 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	layer1 := 1
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no dense ffn_down") {
		t.Fatalf("nil expert off ssm: %v", err)
	}
}

func TestNemotronHMoeRejectsExpertOffMoELayer(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":               "nemotron_h_moe",
		"general.alignment":                  uint32(32),
		"nemotron_h_moe.block_count":         uint32(3),
		"nemotron_h_moe.embedding_length":    uint32(4),
		"nemotron_h_moe.feed_forward_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor("blk.0.ssm_out.weight", 16, 4),
		f32Tensor3("blk.1.ffn_down_exps.weight", 4, 4, 2),
		f32Tensor("blk.1.ffn_down_shexp.weight", 8, 4),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer0, layer1, layer2 := 0, 1, 2
	n, wide := 1, 6
	expert, shared := 0, api.ExpertShared
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, Expert: &expert, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, Expert: &expert, N: &wide, Raw: &raw}}}); err != nil {
		t.Fatalf("catalog n on a MoE layer: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer1, Expert: &shared, N: &n, Raw: &raw}}}); err != nil {
		t.Fatal(err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on ssm: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer0, Expert: &shared, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared on ssm: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer2, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("expert on attention: %v", err)
	}
}

func TestNemotronHMoeLatentExpertIsNotAnAddress(t *testing.T) {
	t.Parallel()
	path := writeLlamaGGUF(t, ggml.KV{
		"general.architecture":               "nemotron_h_moe",
		"general.alignment":                  uint32(32),
		"nemotron_h_moe.block_count":         uint32(1),
		"nemotron_h_moe.embedding_length":    uint32(4),
		"nemotron_h_moe.feed_forward_length": uint32(4),
	}, []*ggml.Tensor{
		f32Tensor3("blk.0.ffn_down_exps.weight", 8, 2, 2),
		f32Tensor("blk.0.ffn_latent_down.weight", 4, 2),
		f32Tensor("blk.0.ffn_latent_up.weight", 2, 4),
		f32Tensor("blk.0.ffn_down_shexp.weight", 4, 4),
	})
	m := &Model{ModelPath: path}
	raw := float32(1)
	layer, n := 0, 1
	expert, shared := 0, api.ExpertShared
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &expert, N: &n, Raw: &raw}}}); err == nil || !strings.Contains(err.Error(), "latent") {
		t.Fatalf("routed latent: %v", err)
	}
	if err := applyNeuronOptions(m, &api.Options{Neurons: []api.NeuronPushRequest{{Layer: &layer, Expert: &shared, N: &n, Raw: &raw}}}); err != nil {
		t.Fatalf("shared: %v", err)
	}
}
