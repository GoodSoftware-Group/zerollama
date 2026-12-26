package server

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/llm"
)

func llamaFamily(arch string) bool {
	a := strings.TrimSpace(arch)
	return a == "llama" || a == "llama-embed"
}

// denseLlamaSteerable is true when architecture is llama or llama-embed, expert_count is 0,
// and neither Mixtral expert layout is present on blk.0.
func denseLlamaSteerable(f *ggml.GGML) bool {
	if f == nil {
		return false
	}
	kv := f.KV()
	if !llamaFamily(kv.Architecture()) {
		return false
	}
	if kv.Uint("expert_count") > 0 {
		return false
	}
	layers := f.Tensors().GroupLayers()
	blk0, ok := layers["blk.0"]
	if !ok {
		return false
	}
	if _, ok := blk0["ffn_gate_exps.weight"]; ok {
		return false
	}
	if _, ok := blk0["ffn_gate.0.weight"]; ok {
		return false
	}
	if _, ok := blk0["ffn_down.weight"]; !ok {
		return false
	}
	return true
}

func modelDenseLlamaSteerable(model *Model) (bool, error) {
	if model == nil || strings.TrimSpace(model.ModelPath) == "" {
		return false, fmt.Errorf("model path is empty")
	}
	f, err := llm.LoadModelMetadata(model.ModelPath)
	if err != nil {
		return false, err
	}
	return denseLlamaSteerable(f), nil
}

// expertLlamaSteerable is true when architecture is llama or llama-embed and expert down tensors exist.
func expertLlamaSteerable(f *ggml.GGML) bool {
	if f == nil {
		return false
	}
	kv := f.KV()
	if !llamaFamily(kv.Architecture()) {
		return false
	}
	if kv.Uint("expert_count") > 0 {
		return true
	}
	layers := f.Tensors().GroupLayers()
	blk0, ok := layers["blk.0"]
	if !ok {
		return false
	}
	if _, ok := blk0["ffn_down_exps.weight"]; ok {
		return true
	}
	return false
}

func modelExpertLlamaSteerable(model *Model) (bool, error) {
	if model == nil || strings.TrimSpace(model.ModelPath) == "" {
		return false, fmt.Errorf("model path is empty")
	}
	f, err := llm.LoadModelMetadata(model.ModelPath)
	if err != nil {
		return false, err
	}
	return expertLlamaSteerable(f), nil
}
