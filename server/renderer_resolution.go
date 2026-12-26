package server

import (
	"strconv"
	"strings"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/model/renderers"
)

const (
	gemma4RendererLegacy = "gemma4"
	gemma4RendererSmall  = "gemma4-small"
	gemma4RendererLarge  = "gemma4-large"

	// Gemma 4 small templates cover the e2b/e4b family, while 26b/31b use the
	// large template. Default to the small prompt unless the model is clearly in
	// the large range.
	gemma4LargeMinParameterCount = 16_000_000_000
)

func resolveRendererName(m *Model) string {
	if m == nil {
		return ""
	}
	if name := defaultRendererForFamily(m); name != "" && m.Config.Renderer == "" {
		return name
	}
	if m.Config.Renderer == "" {
		return ""
	}

	switch m.Config.Renderer {
	case gemma4RendererLegacy:
		return resolveGemma4Renderer(m)
	default:
		return m.Config.Renderer
	}
}

// defaultRendererForFamily picks a chat renderer when the modelfile omits one
// (e.g. eliza-1:9b created with TEMPLATE {{ .Prompt }} only).
func defaultRendererForFamily(m *Model) string {
	if m == nil {
		return ""
	}
	switch m.PrimaryFamily() {
	case "qwen35", "qwen35moe":
		return "qwen3.5"
	case "qwen4exp", "qwen4":
		// Tip GGUF arch; chat template matches qwen3.5 until a dedicated renderer exists.
		return "qwen3.5"
	case "deepseek4", "deepseek3", "deepseek2":
		// Flash/V3/V2 share the deepseek3 chat framing; passthrough {{ .Prompt }}
		// otherwise yields gibberish on /api/chat.
		return "deepseek3"
	case "bailing_hybrid", "bailingmoev3forcausallm":
		return "bailing"
	case "raon1_mini", "raon1miniforcausallm":
		return "raon"
	case "inkling2_loop", "inkling2loopforconditionalgeneration":
		return "inkling"
	default:
		if isGptOSSFamily(m.PrimaryFamily()) || isGptOSSFamily(m.Config.ModelFamily) {
			return "harmony"
		}
		return ""
	}
}

func resolveGemma4Renderer(m *Model) string {
	if m == nil || m.Config.Renderer != gemma4RendererLegacy {
		if m == nil {
			return gemma4RendererLegacy
		}
		return m.Config.Renderer
	}

	if renderer, ok := gemma4RendererFromName(m.ShortName); ok {
		return renderer
	}

	if renderer, ok := gemma4RendererFromName(m.Name); ok {
		return renderer
	}

	if parameterCount, ok := parseHumanParameterCount(m.Config.ModelType); ok {
		return gemma4RendererForParameterCount(parameterCount)
	}

	return gemma4RendererSmall
}

func gemma4RendererForParameterCount(parameterCount uint64) string {
	if parameterCount >= gemma4LargeMinParameterCount {
		return gemma4RendererLarge
	}

	return gemma4RendererSmall
}

func gemma4RendererFromName(name string) (string, bool) {
	lower := strings.ToLower(name)
	switch {
	case strings.Contains(lower, "e2b"), strings.Contains(lower, "e4b"):
		return gemma4RendererSmall, true
	case strings.Contains(lower, "26b"), strings.Contains(lower, "31b"):
		return gemma4RendererLarge, true
	default:
		return "", false
	}
}

func parseHumanParameterCount(s string) (uint64, bool) {
	if s == "" {
		return 0, false
	}

	unit := strings.ToUpper(s[len(s)-1:])
	var multiplier float64
	switch unit {
	case "B":
		multiplier = float64(format.Billion)
	case "M":
		multiplier = float64(format.Million)
	case "K":
		multiplier = float64(format.Thousand)
	default:
		return 0, false
	}

	value, err := strconv.ParseFloat(s[:len(s)-1], 64)
	if err != nil {
		return 0, false
	}

	return uint64(value * multiplier), true
}

func isGemma4Renderer(renderer string) bool {
	switch renderer {
	case gemma4RendererLegacy, gemma4RendererSmall, gemma4RendererLarge:
		return true
	default:
		return false
	}
}

// leadingBOSForModel supplies llama-server with the BOS token Go already rendered.
// Empty when the model uses template/Jinja path instead of a Go renderer.
func leadingBOSForModel(m *Model) string {
	if m == nil || m.Config.Renderer == "" {
		return ""
	}

	return renderers.LeadingBOSForRenderer(resolveRendererName(m))
}
