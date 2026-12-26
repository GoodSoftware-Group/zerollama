package server

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestNeuronFeedForwardChannels(t *testing.T) {
	t.Parallel()
	exps := []*fsggml.Tensor{{
		Name:  "blk.0.ffn_down_exps.weight",
		Shape: []uint64{2880, 2880, 32},
	}}
	kv := fsggml.KV{
		"general.architecture":              "gptoss",
		"gptoss.expert_feed_forward_length": uint32(999),
	}
	if got := neuronFeedForwardChannels(kv, exps); got != 2880 {
		t.Fatalf("exps shape should win: got %d want 2880", got)
	}
	if got := neuronFeedForwardChannels(kv, nil); got != 999 {
		t.Fatalf("expert_feed_forward_length fallback: got %d want 999", got)
	}
	// Disagreeing feed_forward_length must not override the down-projection axis.
	kvDisagree := fsggml.KV{
		"general.architecture":       "gptoss",
		"gptoss.feed_forward_length": uint32(1111),
	}
	if got := neuronFeedForwardChannels(kvDisagree, exps); got != 2880 {
		t.Fatalf("exps shape should win over feed_forward_length: got %d want 2880", got)
	}
	dense := fsggml.KV{
		"general.architecture":      "qwen3",
		"qwen3.feed_forward_length": uint32(12288),
	}
	if got := neuronFeedForwardChannels(dense, nil); got != 12288 {
		t.Fatalf("dense feed_forward_length: got %d want 12288", got)
	}
	// An array feed_forward_length reads as 0. The downs still set the ceiling.
	noKV := fsggml.KV{"general.architecture": "qwen3"}
	downs := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{8, 4}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{32, 4}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{999, 4, 2}},
	}
	if got := neuronFeedForwardChannels(noKV, downs); got != 32 {
		t.Fatalf("down width when feed_forward_length is absent: got %d want 32", got)
	}
}

func TestNeuronFeedForwardChannelsGemma4Max(t *testing.T) {
	t.Parallel()
	kv := fsggml.KV{"general.architecture": "gemma4"}
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{8192, 2048}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{6144, 2048, 8}},
		{Name: "blk.0.ffn_gate.weight", Shape: []uint64{99999, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, tensors); got != 8192 {
		t.Fatalf("gemma4 max of dense+exps: got %d want 8192", got)
	}
	// First-layer exps-only must not steal when a later dense is wider — covered above.
	// Exps-first precedence used by gpt-oss must not apply here.
	moeFirst := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down_exps.weight", Shape: []uint64{3000, 2048, 8}},
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{5000, 2048}},
	}
	if got := neuronFeedForwardChannels(kv, moeFirst); got != 5000 {
		t.Fatalf("gemma4 must not prefer blk.0 exps alone: got %d want 5000", got)
	}
}

func TestNeuronLayerChannelWidthGemma4(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{8192, 2048}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{6144, 2048, 8}},
	}
	if got, err := neuronLayerChannelWidth(tensors, 0, nil); err != nil || got != 4096 {
		t.Fatalf("dense L0: got %d err %v", got, err)
	}
	if got, err := neuronLayerChannelWidth(tensors, 1, nil); err != nil || got != 8192 {
		t.Fatalf("dense L1: got %d err %v", got, err)
	}
	e := 3
	if got, err := neuronLayerChannelWidth(tensors, 1, &e); err != nil || got != 6144 {
		t.Fatalf("expert L1: got %d err %v", got, err)
	}
	if _, err := neuronLayerChannelWidth(tensors, 0, &e); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("dense-only layer with expert: %v", err)
	}
	bad := 8
	if _, err := neuronLayerChannelWidth(tensors, 1, &bad); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("expert id past shape[2]: %v", err)
	}
	shared := api.ExpertShared
	if _, err := neuronLayerChannelWidth(tensors, 1, &shared); err == nil || !strings.Contains(err.Error(), "no shared expert") {
		t.Fatalf("shared expert: %v", err)
	}
}

func TestValidateNeuronLayerAddresses(t *testing.T) {
	t.Parallel()
	tensors := []*fsggml.Tensor{
		{Name: "blk.0.ffn_down.weight", Shape: []uint64{4096, 2048}},
		{Name: "blk.1.ffn_down.weight", Shape: []uint64{8192, 2048}},
		{Name: "blk.1.ffn_down_exps.weight", Shape: []uint64{6144, 2048, 8}},
	}
	ok := []api.NeuronPush{
		{Layer: 0, N: 4095, Raw: 1},
		{Layer: 1, N: 7000, Raw: 1},
	}
	if err := validateNeuronLayerAddresses(tensors, ok); err != nil {
		t.Fatal(err)
	}
	// Legal on the catalog ceiling / wider layer, illegal on this dense layer.
	wideOnShort := []api.NeuronPush{{Layer: 0, N: 5000, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, wideOnShort); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("want per-layer reject, got %v", err)
	}
	e := 0
	denseExpert := []api.NeuronPush{{Layer: 0, Expert: &e, N: 1, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, denseExpert); err == nil || !strings.Contains(err.Error(), "no ffn_down_exps") {
		t.Fatalf("want dense-only expert reject, got %v", err)
	}
	expertOK := []api.NeuronPush{{Layer: 1, Expert: &e, N: 6143, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, expertOK); err != nil {
		t.Fatal(err)
	}
	expertWide := []api.NeuronPush{{Layer: 1, Expert: &e, N: 7000, Raw: 1}}
	if err := validateNeuronLayerAddresses(tensors, expertWide); err == nil || !strings.Contains(err.Error(), "out of range") {
		t.Fatalf("want expert channel reject, got %v", err)
	}
}
