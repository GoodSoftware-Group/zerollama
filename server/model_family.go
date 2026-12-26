package server

import "strings"

// Model family routing for VL and multi-arch manifests.
//
// Why: createModel processes GGUF layers in file order. Vision-language blobs often
// include a clip/mmproj layer before the LLM; ModelFamily was set from whichever
// layer ran first. PrimaryFamily() picks the LLM arch for renderers, parsers,
// thinking tags, and /api/show — without requiring operators to re-pull old tags.

import (
	"slices"

	"github.com/ollama/ollama/types/model"
)

// projectorArchitectures are vision/projector-only GGUF arch strings. They must not
// become the primary ModelFamily when a manifest also includes an LLM layer.
var projectorArchitectures = map[string]struct{}{
	"clip": {},
}

func isProjectorArchitecture(arch string) bool {
	_, ok := projectorArchitectures[arch]
	return ok
}

// llmFamilyPreference orders architectures when picking a primary family from
// ModelFamilies (e.g. clip + qwen35 on VL manifests).
var llmFamilyPreference = []string{
	"qwen35moe", "qwen35", "qwen3next", "qwen3vlmoe", "qwen3vl", "qwen3",
	"gemma4", "gemma3", "llama4", "llama3", "gpt_oss", "gptoss", "gpt-oss", "mistral3",
	"deepseek4", "minimax-m2",
}

// isGptOSSFamily reports whether arch names a GPT-OSS model (GGUF gptoss, HF gpt_oss, etc.).
func isGptOSSFamily(arch string) bool {
	switch strings.ToLower(strings.TrimSpace(arch)) {
	case "gpt_oss", "gptoss", "gpt-oss":
		return true
	default:
		return false
	}
}

// PrimaryFamily returns the LLM architecture for routing renderers, parsers, and
// thinking defaults. Existing VL manifests may store ModelFamily=clip when a
// projector layer was processed first at create time.
func (m *Model) PrimaryFamily() string {
	if m == nil {
		return ""
	}
	return primaryModelFamily(m.Config)
}

func primaryModelFamily(cfg model.ConfigV2) string {
	// Prefer known LLM families when ModelFamilies lists clip + qwen35 (VL manifests).
	for _, pref := range llmFamilyPreference {
		if slices.Contains(cfg.ModelFamilies, pref) {
			return pref
		}
	}
	// Skip "unknown" placeholders left by create when a non-LLM layer ran first.
	if cfg.ModelFamily != "" && cfg.ModelFamily != "unknown" && !isProjectorArchitecture(cfg.ModelFamily) {
		return cfg.ModelFamily
	}
	for _, f := range cfg.ModelFamilies {
		if f == "" || f == "unknown" || isProjectorArchitecture(f) {
			continue
		}
		return f
	}
	// Projector-only manifest (e.g. standalone clip mmproj) — no LLM family to route on.
	return ""
}

func defaultParserForFamily(m *Model) string {
	if m == nil {
		return ""
	}
	switch m.PrimaryFamily() {
	case "qwen35", "qwen35moe":
		return "qwen3.5"
	case "qwen4exp", "qwen4":
		return "qwen3.5"
	case "deepseek4", "deepseek3", "deepseek2":
		return "deepseek3"
	case "bailing_hybrid", "bailingmoev3forcausallm", "raon1_mini", "raon1miniforcausallm":
		return "qwen3-thinking"
	case "inkling2_loop", "inkling2loopforconditionalgeneration":
		return "inkling"
	default:
		if isGptOSSFamily(m.PrimaryFamily()) || isGptOSSFamily(m.Config.ModelFamily) {
			return "harmony"
		}
		return ""
	}
}

func resolveParserName(m *Model) string {
	if m == nil {
		return ""
	}
	if m.Config.Parser != "" {
		return m.Config.Parser
	}
	return defaultParserForFamily(m)
}
