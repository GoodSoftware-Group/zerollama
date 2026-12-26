package neuronatlas

import (
	"fmt"
	"os"
	"strconv"
	"strings"

	fsggml "github.com/ollama/ollama/fs/ggml"
	backendggml "github.com/ollama/ollama/ml/backend/ggml"
)

// IndexOpts configures an offline GGUF weight index.
type IndexOpts struct {
	Model    string
	Digest   string
	GGUFPath string
}

// IndexGGUF builds a Snapshot from a local GGUF path. No serve, no scheduler.
func IndexGGUF(opts IndexOpts) (*Snapshot, error) {
	path := strings.TrimSpace(opts.GGUFPath)
	if path == "" {
		return nil, fmt.Errorf("atlas: empty gguf path")
	}
	if strings.TrimSpace(opts.Digest) == "" {
		return nil, fmt.Errorf("atlas: empty digest")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	// Keep tokenizer arrays so vocab strings are present.
	meta, err := fsggml.Decode(f, -1)
	if err != nil {
		return nil, err
	}
	meta, err = fsggml.MergeSplits(path, meta)
	if err != nil {
		return nil, err
	}

	kv := meta.KV()
	arch := kv.Architecture()
	blocks := int(kv.BlockCount())
	embd := int(kv.EmbeddingLength())
	ffKV := int(kv.Uint("feed_forward_length"))
	expertFFKV := int(kv.Uint("expert_feed_forward_length"))

	vocab := kv.Strings("tokenizer.ggml.tokens")
	tensors := meta.Tensors().Items()

	snap := &Snapshot{
		Model:  opts.Model,
		Digest: opts.Digest,
		Fingerprint: Fingerprint{
			Architecture:    arch,
			BlockCount:      blocks,
			EmbeddingLength: embd,
		},
		Coverage: Coverage{Header: true},
		Tensors:  make([]TensorInfo, 0, len(tensors)),
		Layers:   map[string]LayerSnapshot{},
		Vocab:    append([]string(nil), vocab...),
		GGUFPath: path,
	}
	if len(vocab) > 0 {
		snap.Coverage.Vocab = true
	}

	ffFromDense := 0
	ffFromExps := 0
	ffMaxGemma4 := 0
	ffMaxDeepseek2 := 0
	ffMaxLlama4 := 0
	ffMaxKimiK3 := 0
	ffMaxAssistant := 0
	ffMaxDecision := 0
	ffMaxQwenShared := 0
	ffMaxInkling := 0
	ffMaxDFlash := 0
	ffMaxGranite := 0
	graniteHasExpert := false
	layerKeys := map[int]struct{}{}

	for _, t := range tensors {
		if t == nil {
			continue
		}
		info := TensorInfo{
			Name:  t.Name,
			Shape: append([]uint64(nil), t.Shape...),
			Dtype: t.Type(),
			Kind:  t.Kind,
		}
		snap.Tensors = append(snap.Tensors, info)
		if (arch == "gemma4" || arch == "lfm2moe" || arch == "jamba" || arch == "arctic" || arch == "beam" || arch == "mimo2" || arch == "grok" || arch == "nomic-bert-moe" || arch == "nemotron_h" || arch == "openelm" || arch == "plamo3" || arch == "deci") && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down.weight") || strings.HasSuffix(t.Name, ".ffn_down_exps.weight") ||
				(arch == "nemotron_h" && strings.HasSuffix(t.Name, ".ssm_out.weight"))) {
			if n := int(t.Shape[0]); n > ffMaxGemma4 {
				ffMaxGemma4 = n
			}
		}
		if (arch == "deepseek" || arch == "dots1" || arch == "flint" || arch == "ernie4_5-moe" || arch == "afmoe" || arch == "deepseek2" || arch == "glm4moelite" || arch == "glm4moe" || arch == "exaone-moe" || arch == "deepseekocr" || arch == "deepseek2-ocr" || arch == "nemotron_h_moe" || arch == "hunyuan-moe" || arch == "clover_moe" || arch == "granitemoe" || arch == "granite_swa" || arch == "granitehybrid" || arch == "bailingmoe" || arch == "bailingmoe2" || arch == "bailingmoe3" || arch == "cohere2moe" || arch == "glm5-next" || arch == "qwen4exp" || arch == "kolibri1" || arch == "glm-dsa" || arch == "xing4_0" || arch == "laguna" || arch == "k2-horizon" || arch == "kimi-linear" || arch == "dots3note" || arch == "minimax-m3" || arch == "mistral-large4" || arch == "mistral4" || arch == "step35" || arch == "hy_v3" || arch == "hy_v4" || arch == "deepseek32" || arch == "deepseek4" || arch == "deepseek41") && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down.weight") ||
				strings.HasSuffix(t.Name, ".ffn_down_exps.weight") ||
				strings.HasSuffix(t.Name, ".ffn_down_shexp.weight") ||
				(arch == "nemotron_h_moe" && strings.HasSuffix(t.Name, ".ssm_out.weight"))) {
			if n := int(t.Shape[0]); n > ffMaxDeepseek2 {
				ffMaxDeepseek2 = n
			}
		}
		if arch == "llama4" && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down.weight") ||
				strings.HasSuffix(t.Name, ".ffn_down_exps.weight") ||
				strings.HasSuffix(t.Name, ".ffn_down_shexp.weight")) {
			if n := int(t.Shape[0]); n > ffMaxLlama4 {
				ffMaxLlama4 = n
			}
		}
		if (arch == "qwen2moe" || arch == "qwen35moe" || arch == "qwen3next") && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down_exps.weight") || strings.HasSuffix(t.Name, ".ffn_down_shexp.weight")) {
			if n := int(t.Shape[0]); n > ffMaxQwenShared {
				ffMaxQwenShared = n
			}
		}
		if arch == "inkling2" && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") && strings.HasSuffix(t.Name, ".ffn_down_exps.weight") {
			if n := int(t.Shape[0]); n > ffMaxInkling {
				ffMaxInkling = n
			}
		}
		if arch == "dflash" && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down_exps.weight") || strings.HasSuffix(t.Name, ".ffn_down_shexp.weight")) {
			if n := int(t.Shape[0]); n > ffMaxDFlash {
				ffMaxDFlash = n
			}
		}
		if (arch == "minicpm" || arch == "granite") && len(t.Shape) >= 1 && t.Shape[0] > 0 && strings.HasPrefix(t.Name, "blk.") {
			switch {
			case strings.HasSuffix(t.Name, ".ffn_down_exps.weight"), strings.HasSuffix(t.Name, ".ffn_down_shexp.weight"):
				graniteHasExpert = true
				if n := int(t.Shape[0]); n > ffMaxGranite {
					ffMaxGranite = n
				}
			case strings.HasSuffix(t.Name, ".ffn_down.weight"):
				if n := int(t.Shape[0]); n > ffMaxGranite {
					ffMaxGranite = n
				}
			}
		}
		if (arch == "lfm2" || arch == "modern-bert") && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") && strings.HasSuffix(t.Name, ".ffn_down.weight") {
			if n := int(t.Shape[0]); n > ffMaxDecision {
				ffMaxDecision = n
			}
		}
		if arch == "gemma4-assistant" && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") && strings.HasSuffix(t.Name, ".ffn_down.weight") {
			if n := int(t.Shape[0]); n > ffMaxAssistant {
				ffMaxAssistant = n
			}
		}
		if (arch == "kimi-k3" || arch == "kimi-k31") && len(t.Shape) >= 1 && t.Shape[0] > 0 &&
			strings.HasPrefix(t.Name, "blk.") &&
			(strings.HasSuffix(t.Name, ".ffn_down.weight") ||
				strings.HasSuffix(t.Name, ".ffn_down_shexp.weight")) {
			if n := int(t.Shape[0]); n > ffMaxKimiK3 {
				ffMaxKimiK3 = n
			}
		}

		if t.Name == "token_embd.weight" && len(t.Shape) >= 2 {
			rowOK := embd > 0 && len(vocab) > 0 &&
				int(t.Shape[0]) == embd && int(t.Shape[1]) == len(vocab)
			snap.TokenEmbd = &TokenEmbdMeta{
				Shape:      append([]uint64(nil), t.Shape...),
				Kind:       t.Kind,
				Dtype:      t.Type(),
				SizeBytes:  int64(t.Size()),
				RowIsToken: rowOK,
			}
			snap.Coverage.TokenEmbd = true
		}

		parseName := t.Name
		if arch == "t5" && strings.HasPrefix(parseName, "dec.blk.") {
			parseName = strings.TrimPrefix(parseName, "dec.")
		}
		if arch == "t5encoder" && strings.HasPrefix(parseName, "enc.blk.") {
			parseName = strings.TrimPrefix(parseName, "enc.")
		}
		layer, kind, ok := parseBlockTensor(parseName)
		if !ok {
			continue
		}
		layerKeys[layer] = struct{}{}
		key := strconv.Itoa(layer)
		ls := snap.Layers[key]
		switch kind {
		case "ffn_down", "channel_mix_value", "ssm_out":
			if kind == "channel_mix_value" && arch != "rwkv7" && arch != "rwkv6" {
				ls.Tensors = append(ls.Tensors, info)
				break
			}
			if kind == "ssm_out" && arch != "mamba" && arch != "mamba2" && arch != "nemotron_h" && arch != "nemotron_h_moe" {
				ls.Tensors = append(ls.Tensors, info)
				break
			}
			ls.Tensors = append(ls.Tensors, info)
			if len(t.Shape) != 2 {
				ls.FFNDownShape = append([]uint64(nil), t.Shape...)
				ls.FFNDownSkipped = SkipNot2D
				break
			}
			ne0, ne1 := int(t.Shape[0]), int(t.Shape[1])
			okAxes := embd > 0 && ne1 == embd
			if !okAxes {
				ls.FFNDownShape = append([]uint64(nil), t.Shape...)
				ls.FFNDownSkipped = SkipAxisMismatch
				break
			}
			norms, err := backendggml.ColumnNormsFromNamedGGUF(path, t.Name)
			if err != nil {
				return nil, fmt.Errorf("atlas: layer %d ffn_down norms: %w", layer, err)
			}
			ls.FFNDownNorms = norms
			ls.FFNDownShape = append([]uint64(nil), t.Shape...)
			snap.Coverage.DenseFFNDown = true
			if ffFromDense == 0 {
				ffFromDense = ne0
			}
		case "ffn_down_exps", "ffn_down_shexp":
			ls.ExpertTensors = append(ls.ExpertTensors, info)
			ls.Tensors = append(ls.Tensors, info)
			// Channel count for MoE maps is shape[0] of ffn_down_exps.
			if kind == "ffn_down_exps" && ffFromExps == 0 && len(t.Shape) >= 1 {
				ffFromExps = int(t.Shape[0])
			}
		default:
			ls.Tensors = append(ls.Tensors, info)
		}
		snap.Layers[key] = ls
	}

	// Gemma 4: catalog ceiling is max of every dense and expert down width.
	// DeepSeek2: max of dense, routed, and fused shared (shexp) downs.
	// Llama 4: max of dense MLP, routed, and one-expert shared downs.
	if (arch == "gemma4" || arch == "lfm2moe" || arch == "jamba" || arch == "arctic" || arch == "beam" || arch == "mimo2" || arch == "grok" || arch == "nomic-bert-moe" || arch == "nemotron_h" || arch == "openelm" || arch == "plamo3" || arch == "deci") && ffMaxGemma4 > 0 {
		snap.Fingerprint.FeedForwardLength = ffMaxGemma4
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if (arch == "deepseek" || arch == "dots1" || arch == "flint" || arch == "ernie4_5-moe" || arch == "afmoe" || arch == "deepseek2" || arch == "glm4moelite" || arch == "glm4moe" || arch == "exaone-moe" || arch == "deepseekocr" || arch == "deepseek2-ocr" || arch == "nemotron_h_moe" || arch == "hunyuan-moe" || arch == "clover_moe" || arch == "granitemoe" || arch == "granite_swa" || arch == "granitehybrid" || arch == "bailingmoe" || arch == "bailingmoe2" || arch == "bailingmoe3" || arch == "cohere2moe" || arch == "glm5-next" || arch == "qwen4exp" || arch == "kolibri1" || arch == "glm-dsa" || arch == "xing4_0" || arch == "laguna" || arch == "k2-horizon" || arch == "kimi-linear" || arch == "dots3note" || arch == "minimax-m3" || arch == "mistral-large4" || arch == "mistral4" || arch == "step35" || arch == "hy_v3" || arch == "hy_v4" || arch == "deepseek32" || arch == "deepseek4" || arch == "deepseek41") && ffMaxDeepseek2 > 0 {
		snap.Fingerprint.FeedForwardLength = ffMaxDeepseek2
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if arch == "llama4" && ffMaxLlama4 > 0 {
		snap.Fingerprint.FeedForwardLength = ffMaxLlama4
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if (arch == "kimi-k3" || arch == "kimi-k31") && ffMaxKimiK3 > 0 {
		// Dense lead and the full-width shared expert. Latent routed downs are not the ceiling.
		snap.Fingerprint.FeedForwardLength = ffMaxKimiK3
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if (arch == "qwen2moe" || arch == "qwen35moe" || arch == "qwen3next") && ffMaxQwenShared > 0 {
		// Shared down is the dense width. Routed experts are narrower.
		snap.Fingerprint.FeedForwardLength = ffMaxQwenShared
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if arch == "inkling2" && ffMaxInkling > 0 {
		// Per-layer expert widths. blk.0 can be the narrow layer.
		snap.Fingerprint.FeedForwardLength = ffMaxInkling
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if arch == "dflash" && ffMaxDFlash > 0 {
		// Shared down is the expert length times the shared count.
		snap.Fingerprint.FeedForwardLength = ffMaxDFlash
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if (arch == "lfm2" || arch == "modern-bert") && ffMaxDecision > 0 {
		// Decision-head downs can be wider than feed_forward_length.
		// A stray expert down is not an address.
		n := ffMaxDecision
		if kvN := int(kv.Uint("feed_forward_length")); kvN > n {
			n = kvN
		}
		snap.Fingerprint.FeedForwardLength = n
		if ffMaxDecision > int(kv.Uint("feed_forward_length")) {
			snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
		} else {
			snap.Fingerprint.FeedForwardFrom = FeedForwardFromKV
		}
	} else if (arch == "minicpm" || arch == "granite") && graniteHasExpert && ffMaxGranite > 0 {
		// Shared down can be wider than the routed down. A dense layer down counts too.
		// A file with no expert tensor keeps the KV ceiling so residual push stays eligible.
		snap.Fingerprint.FeedForwardLength = ffMaxGranite
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if ffFromExps > 0 && arch != "maion-coder" && arch != "kimi-k3" && arch != "kimi-k31" && arch != "zonos3" {
		// Expert down shape wins over feed_forward_length when they disagree.
		// maion-coder, kimi-k3, kimi-k31, and zonos3 routed downs are latent, so those files keep the dense width.
		snap.Fingerprint.FeedForwardLength = ffFromExps
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if arch == "gemma4-assistant" && ffMaxAssistant > 0 {
		// Per-layer draft widths. A single feed_forward_length can be the narrow layer.
		snap.Fingerprint.FeedForwardLength = ffMaxAssistant
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if (arch == "mamba" || arch == "mamba2") && int(kv.Uint("ssm.inner_size")) > 0 {
		snap.Fingerprint.FeedForwardLength = int(kv.Uint("ssm.inner_size"))
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromKV
	} else if ffKV > 0 {
		snap.Fingerprint.FeedForwardLength = ffKV
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromKV
	} else if n := fallbackAddressWidth(arch, tensors); n > 0 {
		// An array feed_forward_length reads as 0. The catalog ceiling is the
		// widest address tensor, not the first one in the file.
		snap.Fingerprint.FeedForwardLength = n
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if ffFromDense > 0 {
		snap.Fingerprint.FeedForwardLength = ffFromDense
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromTensor
	} else if expertFFKV > 0 {
		snap.Fingerprint.FeedForwardLength = expertFFKV
		snap.Fingerprint.FeedForwardFrom = FeedForwardFromKV
	}

	if blocks <= 0 && len(layerKeys) > 0 {
		max := -1
		for l := range layerKeys {
			if l > max {
				max = l
			}
		}
		snap.Fingerprint.BlockCount = max + 1
	}

	return snap, nil
}

// fallbackAddressWidth is the catalog ceiling when feed_forward_length is not a
// scalar. Mamba keeps the ssm path above this helper.
func fallbackAddressWidth(arch string, tensors []*fsggml.Tensor) int {
	switch arch {
	case "rwkv6", "rwkv7":
		return maxTensorWidth(tensors, "blk.", ".channel_mix_value.weight")
	case "t5":
		return maxTensorWidth(tensors, "dec.blk.", ".ffn_down.weight")
	case "t5encoder":
		return maxTensorWidth(tensors, "enc.blk.", ".ffn_down.weight")
	case "mamba", "mamba2":
		return 0
	default:
		return maxTensorWidth(tensors, "blk.", ".ffn_down.weight")
	}
}

func maxTensorWidth(tensors []*fsggml.Tensor, prefix, suffix string) int {
	max := 0
	for _, t := range tensors {
		if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 {
			continue
		}
		if !strings.HasPrefix(t.Name, prefix) || !strings.HasSuffix(t.Name, suffix) {
			continue
		}
		if n := int(t.Shape[0]); n > max {
			max = n
		}
	}
	return max
}

// parseBlockTensor returns layer index and short tensor kind for blk.N.* names.
func parseBlockTensor(name string) (layer int, kind string, ok bool) {
	if !strings.HasPrefix(name, "blk.") {
		return 0, "", false
	}
	rest := strings.TrimPrefix(name, "blk.")
	dot := strings.IndexByte(rest, '.')
	if dot <= 0 {
		return 0, "", false
	}
	n, err := strconv.Atoi(rest[:dot])
	if err != nil || n < 0 {
		return 0, "", false
	}
	tail := rest[dot+1:]
	tail = strings.TrimSuffix(tail, ".weight")
	return n, tail, true
}
