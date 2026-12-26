package server

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/server/neuroncatalog"
	modeltype "github.com/ollama/ollama/types/model"
)

func neuronFingerprint(model *Model) (neuroncatalog.Fingerprint, error) {
	if model == nil {
		return neuroncatalog.Fingerprint{}, fmt.Errorf("model is required")
	}
	if model.IsMLX() {
		return neuroncatalog.Fingerprint{}, fmt.Errorf("neuron steer requires a GGUF model")
	}
	if strings.TrimSpace(model.ModelPath) == "" {
		return neuroncatalog.Fingerprint{}, fmt.Errorf("model path is empty")
	}
	f, err := llm.LoadModelMetadata(model.ModelPath)
	if err != nil {
		return neuroncatalog.Fingerprint{}, err
	}
	kv := f.KV()
	arch := kv.Architecture()
	ff := neuronFeedForwardChannels(kv, f.Tensors().Items())
	if ff <= 0 {
		return neuroncatalog.Fingerprint{}, fmt.Errorf("feed_forward_length missing for %s", arch)
	}
	return neuroncatalog.Fingerprint{
		Architecture: arch,
		BlockCount:   int(kv.BlockCount()),
		EmbeddingLen: int(kv.EmbeddingLength()),
		FeedForward:  ff,
	}, nil
}

// kimiSharedExpert is the full-width shared down on kimi-k3 and kimi-k31.
// Routed expert ids stay rejected.
func kimiSharedExpert(arch string, expert *int) bool {
	return (arch == "kimi-k3" || arch == "kimi-k31") && expert != nil && *expert == api.ExpertShared
}

// neuronFeedForwardChannels is the MLP channel count the column reader indexes.
// Prefer blk.0.ffn_down_exps.weight shape[0] when present (MoE / gpt-oss), then
// feed_forward_length, then expert_feed_forward_length.
// Gemma 4 is mixed dense + MoE with per-layer widths: use the max of every
// blk.*.ffn_down and blk.*.ffn_down_exps shape[0] so a legal channel is not
// rejected early by the catalog ceiling.
// DeepSeek2 is mixed dense + routed + fused shared: max of ffn_down,
// ffn_down_exps, and ffn_down_shexp (shexp width is n_ff_exp * shared_count).
// Llama 4 is interleaved dense + routed + one shared of width n_ff_exp:
// max of the same three tensors (shexp equals one expert, not a fused multiple).
func neuronFeedForwardChannels(kv fsggml.KV, tensors []*fsggml.Tensor) int {
	arch := kv.Architecture()
	if arch == "gemma4" || arch == "minicpm" || arch == "granite" || arch == "deepseek" || arch == "dots1" || arch == "flint" || arch == "ernie4_5-moe" || arch == "afmoe" || arch == "deepseek2" || arch == "llama4" || arch == "glm4moelite" || arch == "glm4moe" || arch == "exaone-moe" || arch == "deepseekocr" || arch == "deepseek2-ocr" || arch == "lfm2moe" || arch == "jamba" || arch == "arctic" || arch == "beam" || arch == "mimo2" || arch == "grok" || arch == "nomic-bert-moe" || arch == "nemotron_h" || arch == "nemotron_h_moe" || arch == "hunyuan-moe" || arch == "clover_moe" || arch == "granitemoe" || arch == "granite_swa" || arch == "granitehybrid" || arch == "bailingmoe" || arch == "bailingmoe2" || arch == "bailingmoe3" || arch == "cohere2moe" || arch == "glm5-next" || arch == "qwen4exp" || arch == "kolibri1" || arch == "glm-dsa" || arch == "xing4_0" || arch == "laguna" || arch == "k2-horizon" || arch == "kimi-linear" || arch == "dots3note" || arch == "minimax-m3" || arch == "mistral-large4" || arch == "mistral4" || arch == "step35" || arch == "hy_v3" || arch == "hy_v4" || arch == "deepseek32" || arch == "deepseek4" || arch == "deepseek41" || arch == "openelm" || arch == "plamo3" || arch == "deci" {
		max := 0
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 {
				continue
			}
			name := t.Name
			if !strings.HasPrefix(name, "blk.") {
				continue
			}
			ok := strings.HasSuffix(name, ".ffn_down.weight") ||
				strings.HasSuffix(name, ".ffn_down_exps.weight")
			if (arch == "deepseek" || arch == "dots1" || arch == "flint" || arch == "ernie4_5-moe" || arch == "afmoe" || arch == "deepseek2" || arch == "llama4" || arch == "glm4moelite" || arch == "glm4moe" || arch == "exaone-moe" || arch == "deepseekocr" || arch == "deepseek2-ocr" || arch == "nemotron_h_moe" || arch == "hunyuan-moe" || arch == "clover_moe" || arch == "granitemoe" || arch == "granite_swa" || arch == "granitehybrid" || arch == "bailingmoe" || arch == "bailingmoe2" || arch == "bailingmoe3" || arch == "cohere2moe" || arch == "glm5-next" || arch == "qwen4exp" || arch == "kolibri1" || arch == "glm-dsa" || arch == "xing4_0" || arch == "laguna" || arch == "k2-horizon" || arch == "kimi-linear" || arch == "dots3note" || arch == "minimax-m3" || arch == "mistral-large4" || arch == "mistral4" || arch == "step35" || arch == "hy_v3" || arch == "hy_v4" || arch == "deepseek32" || arch == "deepseek4" || arch == "deepseek41" || arch == "minicpm" || arch == "granite") &&
				strings.HasSuffix(name, ".ffn_down_shexp.weight") {
				ok = true
			}
			// Recurrent Nemotron-H layers are ssm_out. Other families' mixers stay off this ceiling.
			if (arch == "nemotron_h" || arch == "nemotron_h_moe") && strings.HasSuffix(name, ".ssm_out.weight") {
				ok = true
			}
			if ok {
				if n := int(t.Shape[0]); n > max {
					max = n
				}
			}
		}
		if max > 0 {
			return max
		}
	}
	if arch == "maion-coder" {
		// Latent expert downs are not the dense address width.
		if ff := int(kv.Uint("feed_forward_length")); ff > 0 {
			return ff
		}
	}
	if arch == "zonos3" {
		// Later layers store a latent expert down. The address is the dense lead.
		if ff := int(kv.Uint("feed_forward_length")); ff > 0 {
			return ff
		}
		return maxBlockDown(tensors)
	}
	if arch == "kimi-k3" || arch == "kimi-k31" {
		// Latent routed downs are not an address. The ceiling is the wider of
		// the dense lead and the full-width shared expert.
		max := 0
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
				continue
			}
			if !strings.HasSuffix(t.Name, ".ffn_down.weight") && !strings.HasSuffix(t.Name, ".ffn_down_shexp.weight") {
				continue
			}
			if n := int(t.Shape[0]); n > max {
				max = n
			}
		}
		if max > 0 {
			return max
		}
		if ff := int(kv.Uint("feed_forward_length")); ff > 0 {
			return ff
		}
	}
	if arch == "mamba" || arch == "mamba2" {
		// The address is ssm_out, laid out like a dense down of width ssm.inner_size.
		for _, t := range tensors {
			if t == nil || t.Name != "blk.0.ssm_out.weight" || len(t.Shape) < 1 || t.Shape[0] == 0 {
				continue
			}
			return int(t.Shape[0])
		}
		if n := int(kv.Uint("ssm.inner_size")); n > 0 {
			return n
		}
	}
	if arch == "lfm2" || arch == "modern-bert" || arch == "gemma4-assistant" {
		// Decision-head downs, and the assistant draft, can be wider than one feed_forward_length.
		max := int(kv.Uint("feed_forward_length"))
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
				continue
			}
			if !strings.HasSuffix(t.Name, ".ffn_down.weight") {
				continue
			}
			if n := int(t.Shape[0]); n > max {
				max = n
			}
		}
		if max > 0 {
			return max
		}
	}
	if arch == "qwen2moe" || arch == "qwen35moe" || arch == "qwen3next" {
		// The shared down is the dense feed-forward length. Routed experts are narrower.
		max := 0
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
				continue
			}
			if !strings.HasSuffix(t.Name, ".ffn_down_exps.weight") && !strings.HasSuffix(t.Name, ".ffn_down_shexp.weight") {
				continue
			}
			if n := int(t.Shape[0]); n > max {
				max = n
			}
		}
		if max > 0 {
			return max
		}
	}
	if arch == "inkling2" {
		// Each layer stores its own n_ff_exp. A later down can be wider than blk.0.
		max := 0
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
				continue
			}
			if !strings.HasSuffix(t.Name, ".ffn_down_exps.weight") {
				continue
			}
			if n := int(t.Shape[0]); n > max {
				max = n
			}
		}
		if max > 0 {
			return max
		}
	}
	if arch == "dflash" {
		// DSV4 shared down is the expert length times the shared count.
		max := 0
		for _, t := range tensors {
			if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
				continue
			}
			if !strings.HasSuffix(t.Name, ".ffn_down_exps.weight") && !strings.HasSuffix(t.Name, ".ffn_down_shexp.weight") {
				continue
			}
			if n := int(t.Shape[0]); n > max {
				max = n
			}
		}
		if max > 0 {
			return max
		}
	}
	for _, t := range tensors {
		if t == nil || t.Name != "blk.0.ffn_down_exps.weight" {
			continue
		}
		if len(t.Shape) >= 1 && t.Shape[0] > 0 {
			return int(t.Shape[0])
		}
	}
	if ff := int(kv.Uint("feed_forward_length")); ff > 0 {
		return ff
	}
	// Metadata loads keep an array's length and drop its values, so Uint is 0.
	// The address tensors still carry each layer's width. RWKV and T5 must not
	// pick up a decoy blk down.
	if n := maxGraphAddress(arch, tensors); n > 0 {
		return n
	}
	if n := maxBlockDown(tensors); n > 0 {
		return n
	}
	return int(kv.Uint("expert_feed_forward_length"))
}

func maxGraphAddress(arch string, tensors []*fsggml.Tensor) int {
	prefix, suffix := "", ""
	switch arch {
	case "rwkv6", "rwkv7":
		prefix, suffix = "blk.", ".channel_mix_value.weight"
	case "t5":
		prefix, suffix = "dec.blk.", ".ffn_down.weight"
	case "t5encoder":
		prefix, suffix = "enc.blk.", ".ffn_down.weight"
	default:
		return 0
	}
	max := 0
	for _, t := range tensors {
		if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, prefix) {
			continue
		}
		if !strings.HasSuffix(t.Name, suffix) {
			continue
		}
		if n := int(t.Shape[0]); n > max {
			max = n
		}
	}
	return max
}

func maxBlockDown(tensors []*fsggml.Tensor) int {
	max := 0
	for _, t := range tensors {
		if t == nil || len(t.Shape) < 1 || t.Shape[0] == 0 || !strings.HasPrefix(t.Name, "blk.") {
			continue
		}
		if !strings.HasSuffix(t.Name, ".ffn_down.weight") {
			continue
		}
		if n := int(t.Shape[0]); n > max {
			max = n
		}
	}
	return max
}

func neuronCatalogPath(model *Model) string {
	if model == nil {
		return ""
	}
	return strings.TrimSpace(modality.PathFor(model.Config, modeltype.BackendPathNeuronCatalog))
}

// neuronLayerChannelWidth returns shape[0] for the tensor that address uses on
// this layer. expert == nil → blk.{layer}.ffn_down.weight; expert >= 0 →
// blk.{layer}.ffn_down_exps.weight (also checks expert < shape[2]);
// expert == ExpertShared → blk.{layer}.ffn_down_shexp.weight (2D fused width).
func neuronLayerChannelWidth(tensors []*fsggml.Tensor, layer int, expert *int) (int, error) {
	return neuronLayerChannelWidthFor(tensors, layer, expert, "")
}

func neuronLayerChannelWidthFor(tensors []*fsggml.Tensor, layer int, expert *int, arch string) (int, error) {
	if layer < 0 {
		return 0, fmt.Errorf("layer %d out of range", layer)
	}
	name := fmt.Sprintf("blk.%d.ffn_down.weight", layer)
	// These graphs add a tensor that is not blk.N.ffn_down. A file that also
	// stores that name is still addressed by the graph tensor.
	graphOnly := false
	switch arch {
	case "mamba", "mamba2":
		if expert == nil {
			name = fmt.Sprintf("blk.%d.ssm_out.weight", layer)
			graphOnly = true
		}
	case "rwkv6", "rwkv7":
		if expert == nil {
			name = fmt.Sprintf("blk.%d.channel_mix_value.weight", layer)
			graphOnly = true
		}
	case "t5":
		if expert == nil {
			name = fmt.Sprintf("dec.blk.%d.ffn_down.weight", layer)
			graphOnly = true
		}
	case "t5encoder":
		if expert == nil {
			name = fmt.Sprintf("enc.blk.%d.ffn_down.weight", layer)
			graphOnly = true
		}
	}
	shared := false
	routed := false
	if expert != nil {
		if *expert == api.ExpertShared {
			name = fmt.Sprintf("blk.%d.ffn_down_shexp.weight", layer)
			shared = true
		} else {
			name = fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer)
			routed = true
		}
	}
	for _, t := range tensors {
		if t == nil || t.Name != name {
			continue
		}
		if len(t.Shape) < 1 || t.Shape[0] == 0 {
			return 0, fmt.Errorf("%s missing channel axis", name)
		}
		if shared {
			// Fused shared expert is one 2D matrix {n_ff_exp * shared_count, n_embd}.
			if len(t.Shape) != 2 {
				return 0, fmt.Errorf("%s expected 2D fused shared down", name)
			}
		}
		if routed {
			if len(t.Shape) < 3 {
				return 0, fmt.Errorf("%s missing expert axis", name)
			}
			nExpert := int(t.Shape[2])
			if *expert < 0 || *expert >= nExpert {
				return 0, fmt.Errorf("expert %d out of range [0,%d) on layer %d", *expert, nExpert, layer)
			}
		}
		return int(t.Shape[0]), nil
	}
	if shared {
		return 0, fmt.Errorf("layer %d has no shared expert", layer)
	}
	if routed {
		return 0, fmt.Errorf("layer %d has no ffn_down_exps", layer)
	}
	if graphOnly {
		return 0, fmt.Errorf("layer %d has no %s", layer, name)
	}
	// An unnamed architecture still accepts channel_mix_value. A named
	// architecture uses it only for rwkv6 and rwkv7, which return above.
	alt := fmt.Sprintf("blk.%d.channel_mix_value.weight", layer)
	if arch != "" {
		alt = ""
	}
	for _, t := range tensors {
		if t == nil || t.Name != alt {
			continue
		}
		if len(t.Shape) < 1 || t.Shape[0] == 0 {
			return 0, fmt.Errorf("%s missing channel axis", alt)
		}
		return int(t.Shape[0]), nil
	}
	if arch == "mamba" || arch == "mamba2" || arch == "nemotron_h" || arch == "nemotron_h_moe" {
		alt = fmt.Sprintf("blk.%d.ssm_out.weight", layer)
		for _, t := range tensors {
			if t == nil || t.Name != alt {
				continue
			}
			if len(t.Shape) < 1 || t.Shape[0] == 0 {
				return 0, fmt.Errorf("%s missing channel axis", alt)
			}
			return int(t.Shape[0]), nil
		}
	}
	if arch == "t5encoder" {
		alt = fmt.Sprintf("enc.blk.%d.ffn_down.weight", layer)
		for _, t := range tensors {
			if t == nil || t.Name != alt {
				continue
			}
			if len(t.Shape) < 1 || t.Shape[0] == 0 {
				return 0, fmt.Errorf("%s missing channel axis", alt)
			}
			return int(t.Shape[0]), nil
		}
	}
	if arch == "t5" {
		alt = fmt.Sprintf("dec.blk.%d.ffn_down.weight", layer)
		for _, t := range tensors {
			if t == nil || t.Name != alt {
				continue
			}
			if len(t.Shape) < 1 || t.Shape[0] == 0 {
				return 0, fmt.Errorf("%s missing channel axis", alt)
			}
			return int(t.Shape[0]), nil
		}
	}
	return 0, fmt.Errorf("layer %d has no dense ffn_down", layer)
}

func validateNeuronLayerAddresses(tensors []*fsggml.Tensor, pushes []api.NeuronPush) error {
	return validateNeuronLayerAddressesArch("", tensors, pushes)
}

func validateNeuronLayerAddressesArch(arch string, tensors []*fsggml.Tensor, pushes []api.NeuronPush) error {
	for _, p := range pushes {
		width, err := neuronLayerChannelWidthFor(tensors, p.Layer, p.Expert, arch)
		if err != nil {
			return err
		}
		if arch == "grok" && p.Expert == nil && !tensorNamed(tensors, fmt.Sprintf("blk.%d.ffn_up.weight", p.Layer)) {
			// The dense branch runs only when ffn_up is stored. A lone ffn_down is not added.
			return fmt.Errorf("layer %d has no ffn_up", p.Layer)
		}
		if (arch == "kimi-k3" || arch == "kimi-k31") && p.Expert != nil && *p.Expert == api.ExpertShared &&
			!tensorNamed(tensors, fmt.Sprintf("blk.%d.ffn_gate_shexp.weight", p.Layer)) {
			// The shared branch runs only when the gate is stored. A lone ffn_down_shexp is not added.
			return fmt.Errorf("layer %d has no ffn_gate_shexp", p.Layer)
		}
		if routerSplitsLayer(arch) {
			routed := tensorNamed(tensors, fmt.Sprintf("blk.%d.ffn_gate_inp.weight", p.Layer))
			if p.Expert == nil && routed {
				return fmt.Errorf("layer %d has ffn_gate_inp", p.Layer)
			}
			if p.Expert != nil && !routed {
				return fmt.Errorf("layer %d has no ffn_gate_inp", p.Layer)
			}
		}
		if p.N < 0 || p.N >= width {
			kind := "ffn_down"
			if p.Expert == nil && (arch == "mamba" || arch == "mamba2" || nemotronRecurrentLayer(arch, tensors, p.Layer)) {
				kind = "ssm_out"
			}
			if p.Expert != nil {
				if *p.Expert == api.ExpertShared {
					kind = "ffn_down_shexp"
				} else {
					kind = "ffn_down_exps"
				}
			}
			return fmt.Errorf("n %d out of range [0,%d) for layer %d %s", p.N, width, p.Layer, kind)
		}
	}
	return nil
}

// nemotronRecurrentLayer is true when this Nemotron-H block has no dense down.
// Those layers address ssm_out. FFN layers keep the ffn_down kind string.
func nemotronRecurrentLayer(arch string, tensors []*fsggml.Tensor, layer int) bool {
	if arch != "nemotron_h" && arch != "nemotron_h_moe" {
		return false
	}
	want := fmt.Sprintf("blk.%d.ffn_down.weight", layer)
	for _, t := range tensors {
		if t != nil && t.Name == want {
			return false
		}
	}
	return true
}

// applyNeuronOptions resolves options.neurons against the loaded GGUF.
// Returns a user-facing error when the request cannot be steered.
func applyNeuronOptions(model *Model, opts *api.Options) error {
	if opts == nil || len(opts.Neurons) == 0 {
		return nil
	}
	fp, err := neuronFingerprint(model)
	if err != nil {
		return err
	}
	moe := false
	mixed := false
	allowShared := false
	switch fp.Architecture {
	case "qwen", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl", "qwen3tts", "qwen35", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4-assistant", "glm4", "glmocr", "command-r", "cohere2", "falcon", "falcon-h1", "baichuan", "starcoder2", "xverse", "orion", "chatglm", "bloom", "codeshell", "jais", "jais2", "starcoder", "mpt", "refact", "openelm", "arcee", "gptneox", "gpt2", "plamo", "seed_oss", "maincoder", "maion-coder", "spark2_5", "plm", "ernie4_5", "sensenova_u1", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7", "minicpm3", "graniteswitch", "muse-glimmer", "limite", "talkie", "bitnet", "plamo2", "plamo3", "deci", "apertus", "exaone", "exaone4", "internlm2", "olmo", "olmo2", "olmo3", "phi2", "phi3", "smollm3", "stablelm", "mllama", "lfm2", "lfm3", "ricursive", "nanbeige", "hunyuan-dense", "hunyuan_vl", "hrm_text", "nemotron", "nemotron_h", "mamba", "mamba2", "dream", "llada", "chameleon", "cogvlm", "paddleocr", "t5", "t5encoder", "bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "pangu-embedded", "kokoro", "pockettts", "tiny-voca", "zonos3", "eagle3", "dflash-draft", "clef", "vllm-decision2", "laya":
		// dense only. gemma4-assistant is the draft GELU stack (ffn_down), not Gemma 4 MoE.
		// apertus is xIELU: one up projection, then the down.
		// lfm3 is SwiGLU. The optional sandwich post-norm is after the residual.
		// ricursive is SwiGLU. The required sandwich post-norm is after the residual.
		// graniteswitch is SwiGLU. The residual scale is after the residual. The adapter router is not an address.
		// falcon-h1 is SwiGLU. The Mamba mixer is not an address.
		// nanbeige is SwiGLU. Loop passes reuse the physical down. The between-loop norm is not an address.
		// hunyuan-dense and hunyuan_vl share this SwiGLU graph. Q/K norms and RoPE are not addresses.
		// hrm_text is SwiGLU. Later cycles reuse the low and high stacks. The address is the stored block. The attention gate is not an address.
		// maion-coder is SwiGLU on the dense layers. The required post-norm is after the residual. Latent expert layers are not addresses.
		// rwkv7 is squared ReLU. The address is the channel-mix value. The time mix is not an address.
		// rwkv6 is squared ReLU. The address is the channel-mix value. The receptance gate is after that column. The time mix and the layer rescale are not addresses.
		// mamba and mamba2 share this graph. The address is ssm_out. The conv, the scan, and the SwiGLU split are not addresses. Mamba2's grouped norm is not an address.
		// nemotron_h recurrent layers use ssm_out. FFN layers use ffn_down. Attention layers have no down. The conv, the scan, the D skip, and the grouped norm are not addresses.
		// dream is SwiGLU. The non-causal attention and RoPE are not addresses.
		// llada is SwiGLU. Optional MLP biases are loaded and unused. Non-causal attention, RoPE, and the per-layer RoPE frequencies are not addresses.
		// chameleon is SwiGLU. When swin_norm is set, ffn_norm runs after the down and the dose is inside that norm. Q/K norm, RoPE, and the image-logit clamp are not addresses.
		// cogvlm is SwiGLU. The text down is the address. The vision-expert down is the same width and is not an address. Packed QKV, RoPE, and the unused per-layer RoPE frequencies are not addresses.
		// paddleocr is SwiGLU. The optional attention bias stays inside the attention. M-RoPE and the vision projector are not addresses.
		// t5 decoder is ReLU, or gated GELU when the gate tensor is present. The address is dec.blk ffn_down. The encoder down, the relative attention bias, and cross-attention are not addresses.
		// t5encoder is that encoder graph. ReLU, or gated GELU when the gate tensor is present. The address is enc.blk ffn_down. The output norm includes the dose. Relative attention bias is not an address.
		// bert, nomic-bert, jina-bert-v2, and jina-bert-v3 share one graph. bert and jina-bert-v3 are GELU. nomic-bert is SwiGLU. jina-bert-v2 is GEGLU when the up projection holds the gate. The layer-out norm is after the residual. Token types, position embeddings, RoPE, ALiBi, and the CLS head are not addresses.
		// modern-bert is GeGLU by default. The up projection holds the gate. A hidden-act key can select SwiGLU. The pre-norm is before the down. The final norm is before the decision head. The head down is ReLU. RoPE, the optional sliding window, the type embedding, and the scorer are not addresses.
		// neo-bert is SwiGLU. The up projection holds the gate. The pre-norm is before the down. RoPE, the final encoder norm, and the optional classifier tensors are not addresses.
		// eurobert is SwiGLU. The gate is a separate tensor. The pre-norm is before the down. RoPE and the final norm are not addresses.
		// gemma-embedding is gated GELU. The post-norm is after the down, and the dose is inside that norm. Q/K norms, RoPE, the sliding window, the attention post-norm, the final norm, and the optional dense modules are not addresses.
		// gemma-embedding2 is gated GELU. The post-norm is after the down, and the dose is inside that norm. The per-layer embedding and the layer scale are after the residual. Q/K norms, RoPE, the sliding window, the attention post-norm, the final norm, and the output projection are not addresses.
		// pangu-embedded is SwiGLU. The pre-norm is before the down. The attention output bias stays inside the attention. RoPE factors are loaded and unused. The final norm and the output projection are not addresses.
		// kokoro is GELU. One layer is stored and applied on every pass. The address is that stored down. The layer-out norm is after the residual. The token projection, position embeddings, and the duplicated output table are not addresses.
		// pockettts is GELU. The pre-norm is before the down. RoPE, the control vector, the final norm, the duplicated output table, and the flow net are not addresses.
		// tiny-voca is GELU. The depthwise conv is before the up projection. The pre-norm is before that conv. RoPE, the attention bias, the final norm, the duplicated output table, and the duration and vocoder heads are not addresses.
		// qwen3tts reuses the qwen3vl graph. The down is SwiGLU. The codec head, deepstack, Q/K norms, and M-RoPE are not addresses.
		// eagle3 is SwiGLU. The decoder is one layer. The feature fusion, the attention concat, RoPE, the next-token state, the output norm, and the draft-to-target map are not addresses.
		// dflash-draft is SwiGLU. The attention post-norm is before the down. The output norm is after the residual. The target-feature projection, Q/K norms, RoPE, and the cross-attention context are not addresses.
		// clef is SwiGLU. The attention post-norm is before the down. The output norm is after the residual, and the dose is inside the decision scores. The decision head, the delta-net conv, Q/K norms, and RoPE are not addresses.
		// vllm-decision2 reuses the qwen3 backbone. The down is SwiGLU. The output norm includes the dose, and the scoring head reads that hidden state. The scoring head is not an address.
		// laya is GeGLU by default. The up projection holds the gate. A hidden-act key can select another activation. The pre-norm is before the down. The final norm is after the residual. RoPE, the optional sliding window, and the decision head are not addresses.
		// lfm2 decision graph is SwiGLU on the encoder and ReLU on the head. Both downs are full width. The pre-norm is before each down. The output norm is after the encoder residual. The short conv, Q/K norms, RoPE, the type embedding, and the scorer are not addresses.
		// zonos3 dense lead is SwiGLU. Later layers are latent experts and are not addresses. The residual bank and the gated delta net are not addresses.
	case "kimi-k3", "kimi-k31":
		// Dense lead is SITU then ffn_down. MoE layers add a full-width shared expert only when ffn_gate_shexp is stored.
		// Routed experts run in the latent space and are not addresses.
		// KDA, MLA, the cross-layer residual mix, and the kimi-k31 DSA indexer are not addresses.
	case "gemma4":
		// Mixed dense L.N + expert L.E.N; not file-wide MoE; no shared expert.
		mixed = true
	case "jamba":
		// Dense L.N when ffn_gate_inp is absent, otherwise routed L.E.N. No shared expert. The Mamba mixer is not an address.
		mixed = true
	case "arctic":
		// Every layer is dense L.N (width n_embd) plus routed L.E.N. No shared expert.
		mixed = true
	case "lfm2moe":
		// Lead dense L.N, then routed L.E.N. No shared expert. Short conv is not an address.
		mixed = true
	case "beam":
		// Lead dense L.N, then routed L.E.N. No shared expert. ffn_post_norm runs before the scaled residual add.
		mixed = true
	case "grok":
		// Every layer is routed GELU L.E.N. An optional parallel dense GELU L.N is added only when ffn_up is stored, then scaled with the routed branch by sqrt(2)/2. No shared expert. The post-norm is after the hook.
		mixed = true
	case "mimo2":
		// Dense L.N when ffn_gate_inp is absent, otherwise routed sigmoid L.E.N. No shared expert. MTP is not an address.
		mixed = true
	case "dflash":
		// Dense SwiGLU L.N on the base graph and the Mistral Large 4 backbone. A hidden-act key can select GELU or SwiGLU-OAI. DSV4 and DSV4.1 are routed sqrt-softplus L.E.N plus a fused shared L.S.N on every layer. The hyper-connection mix is after the hook. Feature fusion, Q/K norms, RoPE, attention sinks, the mask embedding, the Markov head, and the confidence head are not addresses.
		mixed = true
		allowShared = true
	case "mistral3":
		// Dense SwiGLU L.N when the router is absent. Routed SwiGLU L.E.N on every layer when the router is present. Scoring is softmax and the expert weights are normalized. The shared tensors are loaded and unused. The ada conditioner is not an address.
		mixed = true
	case "minicpm", "granite":
		// Both use the granite graph. Dense SwiGLU L.N when the router is absent. Routed softmax L.E.N when experts are present, plus an optional shared L.S.N with a nil gate. The residual scale is after the hook. RoPE frequencies are not an address.
		mixed = true
		allowShared = true
	case "nomic-bert-moe":
		// Layers whose index modulo the stride is 1 are routed GELU. Scoring is softmax and the selected weights are not renormalized. The other layers are dense GELU. There is no shared expert. The layer-out norm is after the hook.
		mixed = true
	case "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr":
		// Mixed lead dense L.N + routed L.E.N + fused shared L.S.N.
		// deepseek, dots1, flint, ernie4_5-moe, afmoe, granite_swa, granitehybrid, bailingmoe2, bailingmoe3, cohere2moe, glm5-next, glm-dsa, xing4_0, laguna, k2-horizon, kimi-linear, dots3note, minimax-m3, mistral-large4, step35, hy_v3, hy_v4, and deepseek32 are llama.cpp graphs. deepseek2 is the Go engine.
		// ernie4_5-moe stores expert tensors on every layer after the dense lead. The graph adds that residual only when (layer+1) modulo the interleave step is 0. A step of 1 hooks every post-lead layer. Layers between those steps are not addresses.
		// granite_swa and granitehybrid are dense on every layer or routed on every layer. granite_swa keeps the shared up fused.
		// bailingmoe2 is lead dense plus routed plus fused shared. NextN is not an address.
		// bailingmoe3 is lead dense plus routed plus a shared expert. The shared width is the shared feed-forward length, or the expert length times the shared count. KDA and MLA replace the mixer only. MTP is not an address.
		// cohere2moe is lead dense plus routed. A shared expert is present when the shared count is set. The routed and shared outputs are averaged when that expert is present. Gating defaults to sigmoid. MTP is not an address.
		// glm5-next is lead dense plus routed plus a shared expert. Expert width can differ by layer. The shared width is that layer's expert length times the shared count. Gating defaults to sigmoid. The hyper-connection mix is after the hook. MTP is not an address.
		// glm-dsa is lead dense plus routed plus a shared expert whose width is the expert length times the shared count. Gating defaults to sigmoid. MTP is not an address.
		// xing4_0 is lead dense plus routed plus a shared expert of that same width. Gating defaults to softmax. The hyper-connection mix is after the hook. MTP is not an address.
		// laguna is lead dense plus routed plus a shared expert whose width is the shared feed-forward length.
		// k2-horizon is dense until the leading dense count, then routed. Expert width can differ by layer. The shared expert is optional.
		// kimi-linear is dense until the leading dense count, then routed plus a shared expert. KDA and MLA replace the mixer only.
		// dots3note is lead dense plus routed plus a shared expert whose width is the expert length times the shared count. MTP is not an address.
		// minimax-m3 is lead dense plus routed plus a shared expert of that same width. The activation is SwiGLU-OAI.
		// mistral-large4 is lead dense plus routed plus a shared expert of that same width. The routed call has no router bias.
		// mistral4 reuses the DeepSeek2 trunk on the llama.cpp graph. Leading layers are dense SwiGLU L.N. Later layers are routed softmax L.E.N plus a fused shared L.S.N with a nil gate. An f16 amax rescales the pre-down activation and is multiplied back before the router weight. The output norm includes the dose. MLA is not an address. MTP is not built.
		// step35 is dense when ffn_gate_inp is absent, otherwise routed plus a shared expert. Gating defaults to sigmoid. MTP is not an address.
		// hy_v3 is dense when ffn_gate_inp is absent, otherwise routed plus a shared expert. The shared width is the shared feed-forward length, or the expert length when that key is unset. MTP is not an address.
		// hy_v4 is lead dense plus routed plus a shared expert whose width is the expert length times the shared count. The hyper-connection mix is after the hook.
		// deepseek32 is lead dense plus routed plus a shared expert of that same width. MTP is not an address.
		// deepseekocr routes with softmax (no top-k renorm, no weight scale).
		// deepseek2-ocr is the llama.cpp name of that trunk. Leading layers are dense SwiGLU L.N. Later layers are routed softmax L.E.N plus a fused shared L.S.N with a nil gate. The output norm includes the dose. There is no MLA. This graph does not build the MTP block.
		mixed = true
		allowShared = true
	case "llama4":
		// Interleaved dense L.N + routed L.E.N + shared L.S.N (width = one expert).
		mixed = true
		allowShared = true
	case "llama", "llama-embed":
		// llama-embed reuses this graph. The embedding path has no cache and no output projection.
		// Expert files are routed. A loaded shared tensor is not an address.
		ok, err := modelDenseLlamaSteerable(model)
		if err != nil {
			return err
		}
		if ok {
			break
		}
		moeOK, err := modelExpertLlamaSteerable(model)
		if err != nil {
			return err
		}
		if !moeOK {
			return fmt.Errorf("neuron steer is not supported on this llama file")
		}
		moe = true
	// deepseek4 is routed plus shared on every layer. Scoring is sqrt-softplus. Hash routing and the hyper-connection mix are not addresses. MTP is not an address.
	// deepseek41 is the same feed-forward. The router logits are computed in F32 and passed in. Engram and the hyper-connection mix are not addresses. There is no MTP graph.
	// qwen4exp is routed plus a sigmoid-gated shared expert on every layer. Scoring is softmax and the expert weights are normalized. The hyper-connection mix is after the hook. MTP is not an address.
	case "granitemoe":
		// expert_count 0 stores a dense ffn_down. The granite graph adds that column.
		// A routed file keeps L.E.N and an optional L.S.N.
		denseGranite, err := graniteMoeDenseFile(model)
		if err != nil {
			return err
		}
		if !denseGranite {
			moe = true
		}
	case "qwen2moe", "qwen3moe", "qwen3vlmoe", "qwen35moe", "qwen3next", "gptoss", "gpt-oss", "nemotron_h_moe", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "hunyuan-moe", "clover_moe", "bailingmoe", "deepseek4", "deepseek41", "qwen4exp", "kolibri1":
		// deepseek4 is routed plus shared on every layer. Scoring is sqrt-softplus. Hash routing and the hyper-connection mix are not addresses. MTP is not an address.
		// deepseek41 is the same feed-forward. The router logits are computed in F32 and passed in. Engram and the hyper-connection mix are not addresses. There is no MTP graph.
		// qwen4exp is routed plus a sigmoid-gated shared expert on every layer. Scoring is softmax and the expert weights are normalized. The hyper-connection mix is after the hook. MTP is not an address.
		// kolibri1 is routed plus one shared expert on every layer. The selection bias is only for top-k. The post-norm is after the hook.
		// grovemoe is routed softmax on every layer. Top-k uses the sigmoid scores. The chunk experts are not an address.
		// inkling2 is routed SITU on every layer. Scoring is sigmoid and the expert weights are normalized. The post-conv is after the hook. The block mix is not an address.
		// zaya1 is routed SiLU on every layer. The router counts one skip class past the down. The steer table uses the down's expert count. The skip gate and the residual scale are after the hook. CCA is not an address.
		// llada-moe is routed SwiGLU on every layer. Scoring is softmax and the expert weights are not renormalized. There is no shared expert. Non-causal attention and RoPE are not addresses.
		// rnd1 is routed SwiGLU on every layer. Scoring is softmax and the selected weights are renormalized. There is no shared expert. Q/K norms, non-causal attention, and RoPE are not addresses.
		// qwen3moe and qwen3vlmoe are routed only. A shared id is not an address.
		moe = true
	default:
		return fmt.Errorf("neuron steer is not supported on architecture %s", fp.Architecture)
	}
	resolved, err := neuroncatalog.ResolveWithModelCatalog(opts.Neurons, fp, neuronCatalogPath(model))
	if err != nil {
		return err
	}
	meta, err := llm.LoadModelMetadata(model.ModelPath)
	if err != nil {
		return err
	}
	metaKV := meta.KV()
	metaItems := meta.Tensors().Items()
	noShared := fp.Architecture == "gptoss" || fp.Architecture == "gpt-oss" || fp.Architecture == "gemma4" || fp.Architecture == "olmoe" || fp.Architecture == "phimoe" || fp.Architecture == "dbrx" || fp.Architecture == "maple" || fp.Architecture == "smallthinker" || fp.Architecture == "minimax-m2" || fp.Architecture == "minimax-01" || fp.Architecture == "mellum" || fp.Architecture == "grovemoe" || fp.Architecture == "inkling2" || fp.Architecture == "zaya1" || fp.Architecture == "llada-moe" || fp.Architecture == "rnd1" || fp.Architecture == "nomic-bert-moe" || fp.Architecture == "qwen3moe" || fp.Architecture == "qwen3vlmoe" || fp.Architecture == "mistral3" || fp.Architecture == "llama" || fp.Architecture == "llama-embed"
	for _, p := range resolved {
		if mtpSteerLayer(metaKV, metaItems, p.Layer) {
			return fmt.Errorf("layer %d is an MTP block and is not an address", p.Layer)
		}
		if ernieInterleaveSkips(metaKV, p.Layer) {
			return fmt.Errorf("layer %d is between MoE steps and is not an address", p.Layer)
		}
		if mixed {
			if p.Expert != nil && *p.Expert == api.ExpertShared && !allowShared {
				return fmt.Errorf("architecture %s has no shared expert", fp.Architecture)
			}
			continue
		}
		if moe {
			// nemotron_h_moe recurrent layers are dense ssm_out. A nil expert is that address.
			// An expert id is only an address on a layer that stores that down.
			if p.Expert == nil && fp.Architecture != "nemotron_h_moe" {
				return fmt.Errorf("architecture %s requires neurons[].expert (use L.E.N or L.S.N)", fp.Architecture)
			}
			if noShared && *p.Expert == api.ExpertShared {
				return fmt.Errorf("architecture %s has no shared expert", fp.Architecture)
			}
		} else if p.Expert != nil && !kimiSharedExpert(fp.Architecture, p.Expert) {
			return fmt.Errorf("architecture %s does not accept neurons[].expert", fp.Architecture)
		}
	}
	// Dense + mixed: bind n (and expert, when set) to that layer's tensor, not the
	// file-wide feed_forward ceiling. MoE keeps the catalog bound — shared-expert
	// addresses are not a dense ffn_down / ffn_down_exps shape.
	if !moe {
		f, err := llm.LoadModelMetadata(model.ModelPath)
		if err != nil {
			return err
		}
		if err := validateNeuronLayerAddressesArch(fp.Architecture, f.Tensors().Items(), resolved); err != nil {
			return err
		}
	} else if fp.Architecture == "nemotron_h_moe" {
		f, err := llm.LoadModelMetadata(model.ModelPath)
		if err != nil {
			return err
		}
		items := f.Tensors().Items()
		var dense []api.NeuronPush
		for _, p := range resolved {
			if p.Expert == nil {
				dense = append(dense, p)
				continue
			}
			if latentRoutedExpert(fp.Architecture, items, p.Layer, p.Expert) {
				return fmt.Errorf("layer %d routed expert is latent and is not an address", p.Layer)
			}
			// The tensor must exist. n on a real MoE layer stays on the catalog ceiling.
			if _, err := neuronLayerChannelWidthFor(items, p.Layer, p.Expert, fp.Architecture); err != nil {
				return err
			}
		}
		if len(dense) > 0 {
			if err := validateNeuronLayerAddressesArch(fp.Architecture, items, dense); err != nil {
				return err
			}
		}
	} else {
		// The expert id must name a down on that layer. n stays on the catalog ceiling.
		// clover_moe and granitemoe omit the shared down when that count is unset.
		var expertPushes []api.NeuronPush
		for _, p := range resolved {
			if p.Expert != nil {
				expertPushes = append(expertPushes, p)
			}
		}
		if len(expertPushes) > 0 {
			f, err := llm.LoadModelMetadata(model.ModelPath)
			if err != nil {
				return err
			}
			items := f.Tensors().Items()
			for _, p := range expertPushes {
				if _, err := neuronLayerChannelWidthFor(items, p.Layer, p.Expert, fp.Architecture); err != nil {
					return err
				}
			}
		}
	}
	converted, err := convertNeuronDoses(model, resolved)
	if err != nil {
		return err
	}
	opts.ResolvedNeurons = converted
	return nil
}

// latentRoutedExpert reports a Nemotron-H MoE routed down that emits the latent width.
// The graph adds that residual before ffn_latent_up. The shared expert stays on the full-width stream.
func latentRoutedExpert(arch string, tensors []*fsggml.Tensor, layer int, expert *int) bool {
	if arch != "nemotron_h_moe" || expert == nil || *expert == api.ExpertShared || layer < 0 {
		return false
	}
	return tensorNamed(tensors, fmt.Sprintf("blk.%d.ffn_latent_down.weight", layer)) ||
		tensorNamed(tensors, fmt.Sprintf("blk.%d.ffn_latent_up.weight", layer))
}

// ernieInterleaveSkips reports a layer the Ernie 4.5 MoE graph does not hook.
// The loader stores expert tensors on every layer after the dense lead.
// The graph adds the expert residual only when (layer+1) % step == 0.
// Step 1 hooks every post-lead layer. A missing step reads as 0 and stays on the tensor.
func ernieInterleaveSkips(kv fsggml.KV, layer int) bool {
	if kv.Architecture() != "ernie4_5-moe" || layer < 0 {
		return false
	}
	step := int(kv.Uint("interleave_moe_layer_step"))
	if step <= 1 {
		return false
	}
	lead := int(kv.Uint("leading_dense_block_count"))
	if layer < lead {
		return false
	}
	return (layer+1)%step != 0
}

// routerSplitsLayer is true when the graph runs the dense residual only if
// ffn_gate_inp is absent. Gemma 4 keeps the dense down on expert layers.
func routerSplitsLayer(arch string) bool {
	switch arch {
	case "step35", "hy_v3", "mimo2", "jamba":
		return true
	default:
		return false
	}
}

func tensorNamed(tensors []*fsggml.Tensor, name string) bool {
	for _, t := range tensors {
		if t != nil && t.Name == name {
			return true
		}
	}
	return false
}

// mtpSteerLayer reports a nextn block stored inside block_count.
// The trunk graph stops at block_count-nextn, and the MTP graph does not add the column.
// The probe tensor is the one deepseek4 and xing4 use to keep a bare nextn key on the trunk.
// A required Go engine runs every block. Gemma 4 assistant hooks its whole draft stack.
func mtpSteerLayer(kv fsggml.KV, tensors []*fsggml.Tensor, layer int) bool {
	if kv.OllamaEngineRequired() || kv.Architecture() == "gemma4-assistant" {
		return false
	}
	nextn := int(kv.Uint("nextn_predict_layers"))
	blocks := int(kv.BlockCount())
	// nextn == block_count is an MTP-only file. The trunk length is zero.
	if nextn <= 0 || nextn > blocks || layer < 0 {
		return false
	}
	trunk := blocks - nextn
	if layer < trunk {
		return false
	}
	probe := fmt.Sprintf("blk.%d.nextn.eh_proj.weight", trunk)
	for _, t := range tensors {
		if t != nil && t.Name == probe {
			return true
		}
	}
	return false
}

// graniteMoeDenseFile is true when this granitemoe file has no routed down.
func graniteMoeDenseFile(model *Model) (bool, error) {
	if model == nil || strings.TrimSpace(model.ModelPath) == "" {
		return false, fmt.Errorf("model path is empty")
	}
	f, err := llm.LoadModelMetadata(model.ModelPath)
	if err != nil {
		return false, err
	}
	for _, t := range f.Tensors().Items() {
		if t != nil && strings.HasPrefix(t.Name, "blk.") && strings.HasSuffix(t.Name, ".ffn_down_exps.weight") {
			return false, nil
		}
	}
	return true, nil
}

func requestHasNeurons(opts map[string]any) bool {
	if opts == nil {
		return false
	}
	v, ok := opts["neurons"]
	if !ok || v == nil {
		return false
	}
	switch t := v.(type) {
	case []any:
		return len(t) > 0
	case []api.NeuronPushRequest:
		return len(t) > 0
	default:
		return true
	}
}
