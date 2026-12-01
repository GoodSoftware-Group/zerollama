package inkling2

import (
	"encoding/json"
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/model"
)

// LoopConfig is the fixed core replay. Varloop checkpoints are rejected.
type LoopConfig struct {
	CoreStart int  `json:"core_start"`
	CoreEnd   int  `json:"core_end"`
	NumPasses int  `json:"num_passes"`
	GateRank  int  `json:"gate_rank"`
	IsVarLoop bool `json:"is_varloop"`
}

// Config is the Inkling 2 text config (text_config on the VLM json).
type Config struct {
	ModelType             string      `json:"model_type"`
	HiddenSize            int         `json:"hidden_size"`
	NumHiddenLayers       int         `json:"num_hidden_layers"`
	VocabSize             int         `json:"vocab_size"`
	UnpaddedVocab         int         `json:"unpadded_vocab_size"`
	RMSNormEps            float32     `json:"rms_norm_eps"`
	MaxPositionEmbeddings int         `json:"max_position_embeddings"`
	NumAttentionHeads     int         `json:"num_attention_heads"`
	NumKeyValueHeads      int         `json:"num_key_value_heads"`
	HeadDim               int         `json:"head_dim"`
	SWANumAttentionHeads  int         `json:"swa_num_attention_heads"`
	SWANumKeyValueHeads   int         `json:"swa_num_key_value_heads"`
	SWAHeadDim            int         `json:"swa_head_dim"`
	SlidingWindow         int         `json:"sliding_window_size"`
	LocalLayerIDs         []int       `json:"local_layer_ids"`
	LayerTypes            []string    `json:"layer_types"`
	DRel                  int         `json:"d_rel"`
	RelExtent             int         `json:"rel_extent"`
	LogFloor              int         `json:"log_scaling_n_floor"`
	LogAlpha              float32     `json:"log_scaling_alpha"`
	SConvKernel           int         `json:"sconv_kernel_size"`
	IntermediateSize      int         `json:"intermediate_size"`
	NumExperts            int         `json:"n_routed_experts"`
	NumExpertsPerTok      int         `json:"num_experts_per_tok"`
	NumSharedExperts      int         `json:"n_shared_experts"`
	RouteScale            float32     `json:"route_scale"`
	QKClip                float32     `json:"qk_l2_clip_threshold"`
	RelClip               float32     `json:"rel_l2_clip_threshold"`
	LayersPerBlock        int         `json:"n_layers_per_attn_res_block"`
	NormalizeValues       *bool       `json:"attn_res_normalize_values"`
	UseValueNorm          *bool       `json:"use_value_norm_no_gamma"`
	GateCap               float32     `json:"mlp_gate_softcap"`
	UpCap                 float32     `json:"mlp_up_softcap"`
	FinalLogitSoftcap     float32     `json:"final_logit_softcapping"`
	Loop                  *LoopConfig `json:"loop_config"`

	QuantGroupSize int
	QuantBits      int
	QuantMode      string
	TensorQuant    map[string]*model.TensorQuantInfo

	local map[int]bool
}

func parseConfig(data []byte) (*Config, error) {
	var probe struct {
		Text json.RawMessage `json:"text_config"`
	}
	if err := json.Unmarshal(data, &probe); err != nil {
		return nil, err
	}
	raw := data
	if len(probe.Text) > 0 && string(probe.Text) != "null" {
		raw = probe.Text
	}
	cfg := &Config{}
	if err := json.Unmarshal(raw, cfg); err != nil {
		return nil, err
	}
	cfg.applyDefaults()
	if err := cfg.validate(); err != nil {
		return nil, err
	}
	return cfg, nil
}

func (c *Config) applyDefaults() {
	if c.RMSNormEps == 0 {
		c.RMSNormEps = 1e-6
	}
	if c.MaxPositionEmbeddings == 0 {
		c.MaxPositionEmbeddings = 1048576
	}
	if c.HeadDim == 0 && c.NumAttentionHeads > 0 && c.HiddenSize > 0 && c.HiddenSize%c.NumAttentionHeads == 0 {
		c.HeadDim = c.HiddenSize / c.NumAttentionHeads
	}
	if c.NumKeyValueHeads == 0 {
		c.NumKeyValueHeads = c.NumAttentionHeads
	}
	if c.SWANumAttentionHeads == 0 {
		c.SWANumAttentionHeads = c.NumAttentionHeads
	}
	if c.SWANumKeyValueHeads == 0 {
		c.SWANumKeyValueHeads = c.NumKeyValueHeads
	}
	if c.SWAHeadDim == 0 {
		c.SWAHeadDim = c.HeadDim
	}
	if c.DRel == 0 {
		c.DRel = 16
	}
	if c.RelExtent == 0 {
		c.RelExtent = 1024
	}
	if c.SlidingWindow == 0 {
		c.SlidingWindow = 1024
	}
	if c.SConvKernel == 0 {
		c.SConvKernel = 4
	}
	if c.LayersPerBlock == 0 {
		c.LayersPerBlock = 6
	}
	if c.LogAlpha == 0 {
		c.LogAlpha = 0.1
	}
	if c.RouteScale == 0 {
		c.RouteScale = 1
	}
	if c.QKClip == 0 {
		c.QKClip = 22.627417
	}
	if c.RelClip == 0 {
		c.RelClip = 8
	}
	if c.GateCap == 0 {
		c.GateCap = 4
	}
	if c.UpCap == 0 {
		c.UpCap = 25
	}
	if c.UnpaddedVocab == 0 {
		c.UnpaddedVocab = c.VocabSize
	}
}

func (c *Config) validate() error {
	if c.HiddenSize <= 0 || c.NumHiddenLayers <= 0 || c.NumAttentionHeads <= 0 || c.VocabSize <= 0 {
		return fmt.Errorf("inkling2 config missing hidden size, layers, heads, or vocab")
	}
	if c.HeadDim <= 0 || c.DRel <= 0 || c.SConvKernel < 2 {
		return fmt.Errorf("inkling2 config missing head dim, d_rel, or conv kernel")
	}
	if c.NumExperts <= 0 || c.NumExpertsPerTok <= 0 || c.NumExpertsPerTok > c.NumExperts || c.IntermediateSize <= 0 {
		return fmt.Errorf("inkling2 MoE config is incomplete")
	}
	if c.NumSharedExperts != 0 {
		return fmt.Errorf("inkling2 shared experts are not implemented")
	}
	if c.NumAttentionHeads%c.NumKeyValueHeads != 0 || c.SWANumAttentionHeads%c.SWANumKeyValueHeads != 0 {
		return fmt.Errorf("inkling2 query heads are not a multiple of kv heads")
	}
	loop := c.Loop
	if loop == nil {
		return fmt.Errorf("inkling2 loop_config is required")
	}
	block := c.LayersPerBlock
	if !(0 < loop.CoreStart && loop.CoreStart < loop.CoreEnd && loop.CoreEnd <= c.NumHiddenLayers &&
		block > 0 && loop.CoreStart%block == 0 && loop.CoreEnd%block == 0 &&
		loop.NumPasses >= 1 && loop.GateRank >= 1 && !loop.IsVarLoop) {
		return fmt.Errorf("unsupported inkling2 loop_config: %+v", loop)
	}
	return nil
}

func (c *Config) valueNorm() bool       { return flag(c.UseValueNorm, true) }
func (c *Config) normalizeValues() bool { return flag(c.NormalizeValues, true) }

func flag(p *bool, def bool) bool {
	if p == nil {
		return def
	}
	return *p
}

func (c *Config) sliding(index int) bool {
	if len(c.LayerTypes) > 0 {
		if index < 0 || index >= len(c.LayerTypes) {
			return false
		}
		return c.LayerTypes[index] == "hybrid_sliding"
	}
	if c.LocalLayerIDs != nil {
		if c.local == nil {
			c.local = make(map[int]bool, len(c.LocalLayerIDs))
			for _, id := range c.LocalLayerIDs {
				c.local[id] = true
			}
		}
		return c.local[index]
	}
	return (index+1)%6 != 0
}

func (c *Config) attnShape(sliding bool) (heads, kv, dim int) {
	if sliding {
		return c.SWANumAttentionHeads, c.SWANumKeyValueHeads, c.SWAHeadDim
	}
	return c.NumAttentionHeads, c.NumKeyValueHeads, c.HeadDim
}

// windowExtent is the relative-bias width. Sliding layers use the window.
func (c *Config) windowExtent(sliding bool) (window, extent int) {
	if sliding && c.SlidingWindow > 0 {
		return c.SlidingWindow, c.SlidingWindow
	}
	return 0, c.RelExtent
}

// visits is one entry per layer execution. The core is replayed NumPasses times.
func (c *Config) visits() []int {
	n := c.NumHiddenLayers
	loop := c.Loop
	if loop == nil {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	out := make([]int, 0, n+(loop.NumPasses-1)*(loop.CoreEnd-loop.CoreStart))
	for i := 0; i < loop.CoreStart; i++ {
		out = append(out, i)
	}
	for pass := 0; pass < loop.NumPasses; pass++ {
		for i := loop.CoreStart; i < loop.CoreEnd; i++ {
			out = append(out, i)
		}
	}
	for i := loop.CoreEnd; i < n; i++ {
		out = append(out, i)
	}
	return out
}
