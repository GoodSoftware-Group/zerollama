package neuronatlas

import "strings"

// SteerInfo is residual-push / expert-push eligibility for an atlas snapshot.
// It does not mean a switch was measured or that a runner is loaded.
type SteerInfo struct {
	ResidualPush bool   `json:"residual_push"`
	ExpertPush   bool   `json:"expert_push"`
	Architecture string `json:"architecture"`
}

// ResidualPush reports whether chat's options.neurons path accepts this fingerprint
// without looking at expert tensors. Dense qwen2 / qwen3 / qwen35 are enough here;
// dense llama needs ResidualPushSnapshot.
func ResidualPush(fp Fingerprint) bool {
	arch := strings.TrimSpace(fp.Architecture)
	switch arch {
	case "plamo3", "deci", "lfm2", "modern-bert", "gemma4-assistant", "openelm", "nemotron_h":
		// Per-layer down widths. The catalog stores the max as a tensor ceiling.
		return fp.FeedForwardLength > 0
	case "qwen", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl", "qwen3tts", "qwen35", "gemma", "gemma2", "gemma3", "gemma3n", "glm4", "glmocr", "command-r", "cohere2", "falcon", "falcon-h1", "baichuan", "starcoder2", "xverse", "orion", "chatglm", "bloom", "codeshell", "jais", "jais2", "starcoder", "mpt", "refact", "arcee", "gptneox", "gpt2", "plamo", "seed_oss", "maincoder", "maion-coder", "spark2_5", "plm", "ernie4_5", "sensenova_u1", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7", "minicpm3", "minicpm", "granite", "graniteswitch", "muse-glimmer", "limite", "talkie", "bitnet", "plamo2", "apertus", "exaone", "exaone4", "internlm2", "olmo", "olmo2", "olmo3", "phi2", "phi3", "smollm3", "stablelm", "mistral3", "mllama", "lfm3", "ricursive", "nanbeige", "hunyuan-dense", "hunyuan_vl", "hrm_text", "nemotron", "mamba", "mamba2", "dream", "llada", "chameleon", "cogvlm", "paddleocr", "t5", "t5encoder", "bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3", "neo-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "pangu-embedded", "kokoro", "pockettts", "tiny-voca", "zonos3", "eagle3", "dflash", "dflash-draft", "clef", "vllm-decision2", "laya":
		return residualPushFeedForward(fp)
	case "gemma4":
		// Mixed: residual when feed-forward length is known (dense ffn_down).
		// FeedForwardFrom may be "tensor" when the catalog ceiling is max(dense, exps).
		return fp.FeedForwardLength > 0
	case "llama", "llama-embed":
		// Expert tensors live on the snapshot layers; fingerprint alone is not enough.
		return false
	default:
		return false
	}
}

func residualPushFeedForward(fp Fingerprint) bool {
	from := strings.TrimSpace(fp.FeedForwardFrom)
	switch from {
	case FeedForwardFromKV:
		return true
	case FeedForwardFromTensor:
		return false
	case "":
		// Legacy / hand-edited snapshots: length present means chat can read KV.
		return fp.FeedForwardLength > 0
	default:
		return false
	}
}

// ResidualPushSnapshot is ResidualPush for a full weight index, including dense llama
// when no expert tensor names appear on any layer.
func ResidualPushSnapshot(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	fp := snap.Fingerprint
	arch := strings.TrimSpace(fp.Architecture)
	switch arch {
	case "plamo3", "deci", "lfm2", "modern-bert", "gemma4-assistant", "openelm", "nemotron_h":
		// Per-layer down widths. The catalog stores the max as a tensor ceiling.
		return fp.FeedForwardLength > 0
	case "granitemoe":
		// expert_count 0 stores a dense ffn_down. A routed file keeps expert addresses.
		return snap.Coverage.DenseFFNDown && !snapshotHasRoutedDown(snap)
	case "qwen", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl", "qwen3tts", "qwen35", "gemma", "gemma2", "gemma3", "gemma3n", "glm4", "glmocr", "command-r", "cohere2", "falcon", "falcon-h1", "baichuan", "starcoder2", "xverse", "orion", "chatglm", "bloom", "codeshell", "jais", "jais2", "starcoder", "mpt", "refact", "arcee", "gptneox", "gpt2", "plamo", "seed_oss", "maincoder", "maion-coder", "spark2_5", "plm", "ernie4_5", "sensenova_u1", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7", "minicpm3", "minicpm", "granite", "graniteswitch", "muse-glimmer", "limite", "talkie", "bitnet", "plamo2", "apertus", "exaone", "exaone4", "internlm2", "olmo", "olmo2", "olmo3", "phi2", "phi3", "smollm3", "stablelm", "mistral3", "mllama", "lfm3", "ricursive", "nanbeige", "hunyuan-dense", "hunyuan_vl", "hrm_text", "nemotron", "mamba", "mamba2", "dream", "llada", "chameleon", "cogvlm", "paddleocr", "t5", "t5encoder", "bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3", "neo-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "pangu-embedded", "kokoro", "pockettts", "tiny-voca", "zonos3", "eagle3", "dflash", "dflash-draft", "clef", "vllm-decision2", "laya":
		return residualPushFeedForward(fp)
	case "gemma4", "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "llama4", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "nomic-bert-moe", "nemotron_h_moe":
		return snap.Coverage.DenseFFNDown
	case "llama", "llama-embed":
		if !residualPushFeedForward(fp) {
			return false
		}
		return !snapshotHasExpertTensors(snap)
	case "kimi-k3", "kimi-k31":
		return snap.Coverage.DenseFFNDown
	default:
		return false
	}
}

func snapshotHasExpertTensors(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	for _, ls := range snap.Layers {
		for _, t := range ls.ExpertTensors {
			if isExpertTensorKind(tensorKind(t.Name)) {
				return true
			}
		}
		for _, t := range ls.Tensors {
			if isExpertTensorKind(tensorKind(t.Name)) {
				return true
			}
		}
	}
	return false
}

func tensorKind(name string) string {
	_, kind, ok := parseBlockTensor(name)
	if !ok {
		return ""
	}
	return kind
}

func isExpertTensorKind(kind string) bool {
	switch kind {
	case "ffn_gate_exps", "ffn_down_exps", "ffn_down_shexp", "ffn_up_exps", "ffn_gate_inp":
		return true
	}
	// Mixtral 8x7B: blk.N.ffn_gate.0.weight → kind ffn_gate.0
	if strings.HasPrefix(kind, "ffn_gate.") || strings.HasPrefix(kind, "ffn_up.") || strings.HasPrefix(kind, "ffn_down.") {
		rest := kind[strings.IndexByte(kind, '.')+1:]
		if rest != "" && rest != "weight" {
			return true
		}
	}
	return false
}

// ExpertPush reports whether options.neurons with expert=… is accepted for this
// fingerprint family. Expert tensors are checked on the snapshot when available.
func ExpertPush(fp Fingerprint) bool {
	switch strings.TrimSpace(fp.Architecture) {
	case "qwen2moe", "qwen3moe", "qwen3vlmoe", "qwen35moe", "qwen3next", "gptoss", "gpt-oss", "gemma4", "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "llama4", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "nomic-bert-moe", "nemotron_h_moe", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "hunyuan-moe", "clover_moe", "granitemoe", "bailingmoe", "deepseek4", "deepseek41", "qwen4exp", "kolibri1", "mistral3", "minicpm", "granite", "dflash":
		return true
	default:
		return false
	}
}

// ExpertPushSnapshot is ExpertPush when the weight index has an expert down tensor.
func ExpertPushSnapshot(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	fp := snap.Fingerprint
	arch := strings.TrimSpace(fp.Architecture)
	switch arch {
	case "qwen2moe", "qwen3moe", "qwen3vlmoe", "qwen35moe", "qwen3next", "gptoss", "gpt-oss", "gemma4", "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "llama4", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "nomic-bert-moe", "nemotron_h_moe", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "hunyuan-moe", "clover_moe", "granitemoe", "bailingmoe", "deepseek4", "deepseek41", "qwen4exp", "kolibri1", "mistral3", "minicpm", "granite", "dflash":
		return snapshotHasExpertDown(snap)
	case "llama", "llama-embed":
		return snapshotHasExpertDown(snap)
	case "kimi-k3", "kimi-k31":
		return snapshotHasSharedDown(snap)
	default:
		return false
	}
}

func snapshotHasSharedDown(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	for _, ls := range snap.Layers {
		for _, t := range ls.ExpertTensors {
			if tensorKind(t.Name) == "ffn_down_shexp" {
				return true
			}
		}
		for _, t := range ls.Tensors {
			if tensorKind(t.Name) == "ffn_down_shexp" {
				return true
			}
		}
	}
	return false
}

func snapshotHasRoutedDown(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	for _, ls := range snap.Layers {
		for _, t := range ls.ExpertTensors {
			if tensorKind(t.Name) == "ffn_down_exps" {
				return true
			}
		}
		for _, t := range ls.Tensors {
			if tensorKind(t.Name) == "ffn_down_exps" {
				return true
			}
		}
	}
	return false
}

func snapshotHasExpertDown(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	for _, ls := range snap.Layers {
		for _, t := range ls.ExpertTensors {
			kind := tensorKind(t.Name)
			if kind == "ffn_down_exps" || kind == "ffn_down_shexp" {
				return true
			}
		}
		for _, t := range ls.Tensors {
			kind := tensorKind(t.Name)
			if kind == "ffn_down_exps" || kind == "ffn_down_shexp" {
				return true
			}
		}
	}
	return false
}

// SteerForFingerprint builds the model-level steer object when only the fingerprint
// is known. Dense llama stays false here; use SteerForSnapshot.
func SteerForFingerprint(fp Fingerprint) SteerInfo {
	return SteerInfo{
		ResidualPush: ResidualPush(fp),
		ExpertPush:   ExpertPush(fp),
		Architecture: strings.TrimSpace(fp.Architecture),
	}
}

// SteerForSnapshot is the model-level steer object for atlas GET responses.
func SteerForSnapshot(snap *Snapshot) SteerInfo {
	if snap == nil {
		return SteerInfo{}
	}
	return SteerInfo{
		ResidualPush: ResidualPushSnapshot(snap),
		ExpertPush:   ExpertPushSnapshot(snap),
		Architecture: strings.TrimSpace(snap.Fingerprint.Architecture),
	}
}

// SteerForLayer is ResidualPush for one block. A skipped or missing dense
// ffn_down keeps residual_push false even when the model family is eligible.
// Prefer SteerForLayerSnapshot when the full index is available (dense llama).
func SteerForLayer(fp Fingerprint, ls LayerSnapshot) SteerInfo {
	info := SteerForFingerprint(fp)
	if info.ResidualPush {
		if strings.TrimSpace(ls.FFNDownSkipped) != "" || len(ls.FFNDownNorms) == 0 {
			info.ResidualPush = false
		}
	}
	if info.ExpertPush {
		info.ExpertPush = layerHasExpertDown(ls)
	}
	return info
}

// SteerForLayerSnapshot uses the full snapshot for family eligibility (dense llama
// needs no expert tensors anywhere), then clears the flag when this layer's
// dense ffn_down is missing or skipped.
func SteerForLayerSnapshot(snap *Snapshot, ls LayerSnapshot) SteerInfo {
	info := SteerForSnapshot(snap)
	if info.ResidualPush {
		if strings.TrimSpace(ls.FFNDownSkipped) != "" || len(ls.FFNDownNorms) == 0 {
			info.ResidualPush = false
		}
	}
	if info.ExpertPush {
		info.ExpertPush = layerHasExpertDown(ls)
	}
	return info
}

func layerHasExpertDown(ls LayerSnapshot) bool {
	for _, t := range ls.ExpertTensors {
		kind := tensorKind(t.Name)
		if kind == "ffn_down_exps" || kind == "ffn_down_shexp" {
			return true
		}
	}
	for _, t := range ls.Tensors {
		kind := tensorKind(t.Name)
		if kind == "ffn_down_exps" || kind == "ffn_down_shexp" {
			return true
		}
	}
	return false
}
