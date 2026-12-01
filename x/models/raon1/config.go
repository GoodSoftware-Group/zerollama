package raon1

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/model"
)

// RDAConfig selects the linear layers. Layer ids in the lists are 1-based
// and together cover every layer.
type RDAConfig struct {
	NumHeads       int      `json:"num_heads"`
	HeadDim        int      `json:"head_dim"`
	ConvKernel     int      `json:"conv_kernel_size"`
	FullRankGate   *bool    `json:"full_rank_gate"`
	GateLowerBound *float32 `json:"gate_lower_bound"`
	RDALayers      []int    `json:"rda_layers"`
	MLALayers      []int    `json:"mla_layers"`
}

// Steering is the checkpoint's default reasoning-effort residual.
type Steering struct {
	Default string             `json:"default"`
	Alpha   map[string]float64 `json:"alpha"`
	Layers  []int              `json:"layers"`
}

// Config is the Raon 1 Mini text config.
type Config struct {
	ModelType             string          `json:"model_type"`
	HiddenSize            int             `json:"hidden_size"`
	NumHiddenLayers       int             `json:"num_hidden_layers"`
	VocabSize             int             `json:"vocab_size"`
	NumAttentionHeads     int             `json:"num_attention_heads"`
	HeadDim               int             `json:"head_dim"`
	VHeadDim              int             `json:"v_head_dim"`
	QKNopeHeadDim         int             `json:"qk_nope_head_dim"`
	QKRopeHeadDim         int             `json:"qk_rope_head_dim"`
	QLoraRank             int             `json:"q_lora_rank"`
	KVLoraRank            int             `json:"kv_lora_rank"`
	IntermediateSize      int             `json:"intermediate_size"`
	MoEIntermediateSize   int             `json:"moe_intermediate_size"`
	NumExperts            int             `json:"num_experts"`
	NumExpertsPerTok      int             `json:"num_experts_per_token"`
	NumSharedExperts      int             `json:"num_shared_experts"`
	FirstKDenseReplace    int             `json:"first_k_dense_replace"`
	MoELayerFreq          int             `json:"moe_layer_freq"`
	RMSNormEps            float32         `json:"rms_norm_eps"`
	MLALatentNormEps      float32         `json:"mla_latent_norm_eps"`
	MHCSelectorEps        float32         `json:"raon_mhc_selector_eps"`
	MHCStreams            int             `json:"raon_mhc_streams"`
	MHCPostFactor         float32         `json:"raon_mhc_post_factor"`
	SituBeta              float32         `json:"activation_situ_beta"`
	SituLinearBeta        float32         `json:"activation_situ_linear_beta"`
	RoutedScaling         float32         `json:"routed_scaling_factor"`
	Renorm                *bool           `json:"moe_renormalize"`
	HiddenAct             string          `json:"hidden_act"`
	RouterAct             string          `json:"moe_router_activation_func"`
	UseGroupedTopK        bool            `json:"use_grouped_topk"`
	LatentMoE             bool            `json:"latent_moe_use_norm"`
	RoutedExpertHidden    *float64        `json:"routed_expert_hidden_size"`
	MLAUseNope            *bool           `json:"mla_use_nope"`
	MLAUseOutputGate      *bool           `json:"mla_use_output_gate"`
	AttnResBlockSize      *int            `json:"attn_res_block_size"`
	NumNextN              int             `json:"num_nextn_predict_layers"`
	TieWordEmbeddings     bool            `json:"tie_word_embeddings"`
	MaxPositionEmbeddings int             `json:"max_position_embeddings"`
	Rope                  json.RawMessage `json:"rope_parameters"`
	RDA                   RDAConfig       `json:"rda_config"`
	Steering              *Steering       `json:"reasoning_effort_steering"`

	// EffortAlpha is the checkpoint default (high for the mini pack).
	EffortAlpha float32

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
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return &cfg, nil
}

func (c *Config) applyDefaults() {
	if c.RMSNormEps == 0 {
		c.RMSNormEps = 1e-5
	}
	if c.MLALatentNormEps == 0 {
		c.MLALatentNormEps = 1e-6
	}
	if c.MHCSelectorEps == 0 {
		c.MHCSelectorEps = 1e-5
	}
	if c.MHCPostFactor == 0 {
		c.MHCPostFactor = 2
	}
	if c.MHCStreams == 0 {
		c.MHCStreams = 4
	}
	if c.SituBeta == 0 {
		c.SituBeta = 4
	}
	if c.SituLinearBeta == 0 {
		c.SituLinearBeta = 25
	}
	if c.RoutedScaling == 0 {
		c.RoutedScaling = 1
	}
	if c.MoELayerFreq == 0 {
		c.MoELayerFreq = 1
	}
	if c.RDA.ConvKernel == 0 {
		c.RDA.ConvKernel = 4
	}
	if c.RDA.NumHeads == 0 {
		c.RDA.NumHeads = c.NumAttentionHeads
	}
	if c.RDA.HeadDim == 0 {
		c.RDA.HeadDim = c.HeadDim
	}
	if c.VHeadDim == 0 {
		c.VHeadDim = c.HeadDim
	}
	if c.HiddenAct == "" {
		c.HiddenAct = "situ"
	}
	if c.RouterAct == "" {
		c.RouterAct = "sigmoid"
	}
	if c.MaxPositionEmbeddings == 0 {
		c.MaxPositionEmbeddings = 262144
	}
	if c.Steering != nil && c.Steering.Default == "" {
		c.Steering.Default = "high"
	}
}

func (c *Config) validate() error {
	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.VocabSize <= 0 || c.NumAttentionHeads <= 0 {
		return fmt.Errorf("hidden size, layer count, vocab, and heads must be positive")
	}
	if c.MHCStreams < 2 {
		return fmt.Errorf("raon_mhc_streams %d", c.MHCStreams)
	}
	if c.MoELayerFreq < 1 {
		return fmt.Errorf("moe_layer_freq %d", c.MoELayerFreq)
	}
	if c.HiddenAct != "situ" {
		return fmt.Errorf("hidden_act %q", c.HiddenAct)
	}
	if c.RouterAct != "sigmoid" {
		return fmt.Errorf("moe_router_activation_func %q", c.RouterAct)
	}
	if c.UseGroupedTopK {
		return fmt.Errorf("grouped top-k routing is not applied")
	}
	if c.LatentMoE || c.RoutedExpertHidden != nil {
		return fmt.Errorf("latent MoE is not applied")
	}
	if c.MLAUseNope != nil && !*c.MLAUseNope {
		return fmt.Errorf("mla_use_nope is required")
	}
	if c.AttnResBlockSize != nil {
		return fmt.Errorf("attn_res_block_size is not applied")
	}
	if c.NumNextN > 0 {
		return fmt.Errorf("num_nextn_predict_layers %d is not applied", c.NumNextN)
	}
	rope := bytes.TrimSpace(c.Rope)
	if len(rope) > 0 && string(rope) != "null" {
		return fmt.Errorf("rope_parameters are not applied")
	}
	if c.RDA.FullRankGate != nil && !*c.RDA.FullRankGate {
		return fmt.Errorf("full-rank RDA gates are required")
	}
	if c.RDA.NumHeads <= 0 || c.RDA.HeadDim <= 0 || c.RDA.ConvKernel < 1 {
		return fmt.Errorf("rda heads, head dim, and conv kernel must be positive")
	}
	if len(c.RDA.MLALayers) > 0 {
		if c.QLoraRank <= 0 || c.KVLoraRank <= 0 || c.QKNopeHeadDim <= 0 || c.QKRopeHeadDim <= 0 || c.VHeadDim <= 0 {
			return fmt.Errorf("mla ranks and head dims must be positive")
		}
	}
	seen := map[int]string{}
	for _, id := range c.RDA.RDALayers {
		if id < 1 || id > c.NumHiddenLayers {
			return fmt.Errorf("rda layer %d", id)
		}
		if prev, ok := seen[id]; ok {
			return fmt.Errorf("layer %d is both %s and rda", id, prev)
		}
		seen[id] = "rda"
	}
	for _, id := range c.RDA.MLALayers {
		if id < 1 || id > c.NumHiddenLayers {
			return fmt.Errorf("mla layer %d", id)
		}
		if prev, ok := seen[id]; ok {
			return fmt.Errorf("layer %d is both %s and mla", id, prev)
		}
		seen[id] = "mla"
	}
	if len(seen) != c.NumHiddenLayers {
		return fmt.Errorf("rda and mla lists cover %d of %d layers", len(seen), c.NumHiddenLayers)
	}
	if c.FirstKDenseReplace < c.NumHiddenLayers {
		if c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts {
			return fmt.Errorf("invalid expert count")
		}
		if c.MoEIntermediateSize <= 0 {
			return fmt.Errorf("moe intermediate size must be positive")
		}
	}
	if c.FirstKDenseReplace > 0 && c.IntermediateSize <= 0 {
		return fmt.Errorf("intermediate size must be positive")
	}
	if c.Steering != nil {
		alpha, ok := c.Steering.Alpha[c.Steering.Default]
		if c.Steering.Default == "" || c.Steering.Default == "none" || !ok || math.IsNaN(alpha) || math.IsInf(alpha, 0) || alpha < 0 {
			return fmt.Errorf("reasoning effort %q has no alpha", c.Steering.Default)
		}
		if len(c.Steering.Layers) == 0 {
			return fmt.Errorf("reasoning effort layers are empty")
		}
		for _, i := range c.Steering.Layers {
			if i < 0 || i >= c.NumHiddenLayers || !c.moe(i) {
				return fmt.Errorf("reasoning effort layer %d", i)
			}
		}
		c.EffortAlpha = float32(alpha)
	}
	return nil
}

func (c *Config) linear(index int) bool {
	return contains(c.RDA.RDALayers, index+1)
}

func (c *Config) moe(index int) bool {
	if c.NumExperts <= 0 || c.MoELayerFreq <= 0 {
		return false
	}
	return index >= c.FirstKDenseReplace && index%c.MoELayerFreq == 0
}

func (c *Config) steered(index int) bool {
	return c.Steering != nil && c.moe(index) && contains(c.Steering.Layers, index)
}

func (c *Config) outputGate() bool {
	return c.MLAUseOutputGate == nil || *c.MLAUseOutputGate
}

func (c *Config) renormalize() bool {
	return c.Renorm == nil || *c.Renorm
}

func contains(xs []int, v int) bool {
	for _, x := range xs {
		if x == v {
			return true
		}
	}
	return false
}
