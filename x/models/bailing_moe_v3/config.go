package bailing_moe_v3

import (
	"encoding/json"

	"github.com/ollama/ollama/x/mlxrunner/model"
)

// Config is the Ling / BailingMoeV3 text config.
// KDA layers and MLA layers alternate by layer_group_size. The RCO pack
// also carries per-layer SwiGLU clamps that the stock mlx-lm class drops.
type Config struct {
	ModelType             string  `json:"model_type"`
	HiddenSize            int32   `json:"hidden_size"`
	IntermediateSize      int32   `json:"intermediate_size"`
	NumHiddenLayers       int32   `json:"num_hidden_layers"`
	NumAttentionHeads     int32   `json:"num_attention_heads"`
	HeadDim               int32   `json:"head_dim"`
	VocabSize             int32   `json:"vocab_size"`
	MaxPositionEmbeddings int32   `json:"max_position_embeddings"`
	RMSNormEps            float32 `json:"rms_norm_eps"`
	RopeTheta             float32 `json:"rope_theta"`
	TieWordEmbeddings     bool    `json:"tie_word_embeddings"`

	LayerGroupSize      int32    `json:"layer_group_size"`
	QLoraRank           *int32   `json:"q_lora_rank"`
	KVLoraRank          int32    `json:"kv_lora_rank"`
	QKNopeHeadDim       int32    `json:"qk_nope_head_dim"`
	QKRopeHeadDim       int32    `json:"qk_rope_head_dim"`
	VHeadDim            int32    `json:"v_head_dim"`
	ShortConvKernelSize int32    `json:"short_conv_kernel_size"`
	KDALowerBound       *float32 `json:"kda_lower_bound"`
	KDASafeGate         *bool    `json:"kda_safe_gate"`
	NoKDALora           *bool    `json:"no_kda_lora"`
	RopeInterleave      *bool    `json:"rope_interleave"`

	NumExperts                      int32      `json:"num_experts"`
	NumExpertsPerTok                int32      `json:"num_experts_per_tok"`
	NGroup                          int32      `json:"n_group"`
	TopkGroup                       int32      `json:"topk_group"`
	RoutedScalingFactor             float32    `json:"routed_scaling_factor"`
	MoeIntermediateSize             int32      `json:"moe_intermediate_size"`
	NumSharedExperts                int32      `json:"num_shared_experts"`
	MoeSharedExpertIntermediateSize int32      `json:"moe_shared_expert_intermediate_size"`
	FirstKDenseReplace              int32      `json:"first_k_dense_replace"`
	ExpertSwigluLimit               []*float64 `json:"expert_swiglu_limit_list"`
	ShareExpertSwigluLimit          []*float64 `json:"share_expert_swiglu_limit_list"`

	QuantGroupSize int
	QuantBits      int
	QuantMode      string
	TensorQuant    map[string]*model.TensorQuantInfo
}

func parseConfig(data []byte) (*Config, error) {
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	if cfg.RMSNormEps == 0 {
		cfg.RMSNormEps = 1e-6
	}
	if cfg.HeadDim == 0 {
		cfg.HeadDim = 128
	}
	if cfg.LayerGroupSize == 0 {
		cfg.LayerGroupSize = 4
	}
	if cfg.ShortConvKernelSize == 0 {
		cfg.ShortConvKernelSize = 4
	}
	if cfg.RopeTheta == 0 {
		cfg.RopeTheta = 10000
	}
	if cfg.VHeadDim == 0 {
		cfg.VHeadDim = cfg.HeadDim
	}
	if cfg.NGroup == 0 {
		cfg.NGroup = 1
	}
	if cfg.TopkGroup == 0 {
		cfg.TopkGroup = cfg.NGroup
	}
	if cfg.RoutedScalingFactor == 0 {
		cfg.RoutedScalingFactor = 1
	}
	if cfg.NumSharedExperts == 0 {
		cfg.NumSharedExperts = 1
	}
	return &cfg, nil
}

func flagOr(p *bool, def bool) bool {
	if p == nil {
		return def
	}
	return *p
}

// IsKDALayer reports whether layer i runs the short-conv gated-delta mixer.
// MLA layers are the last layer of each group, plus any tail past a whole
// number of groups. Matches mlx-lm bailing_moe_v3._is_kda_layer.
func IsKDALayer(layer, group, nLayers int) bool {
	if group <= 0 {
		return true
	}
	if (layer+1)%group == 0 {
		return false
	}
	if layer >= (nLayers/group)*group {
		return false
	}
	return true
}

// SwigluLimit returns the per-layer clamp, or 0 when the list is missing,
// the index is out of range, or the checkpoint stored 0 / null (no clamp).
func SwigluLimit(list []*float64, layer int) float32 {
	if layer < 0 || layer >= len(list) || list[layer] == nil || *list[layer] == 0 {
		return 0
	}
	return float32(*list[layer])
}

func (c *Config) kdaLayer(i int) bool {
	return IsKDALayer(i, int(c.LayerGroupSize), int(c.NumHiddenLayers))
}

func (c *Config) moeLayer(i int) bool {
	return c.NumExperts > 0 && int32(i) >= c.FirstKDenseReplace
}

func (c *Config) ropeInterleave() bool {
	return flagOr(c.RopeInterleave, true)
}
