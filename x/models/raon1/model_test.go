package raon1

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
)

func skipIfNoMLX(t *testing.T) {
	t.Helper()
	if err := mlx.CheckInit(); err != nil {
		t.Skipf("MLX not available: %v", err)
	}
}

const tinyJSON = `{
  "hidden_size": 8,
  "num_hidden_layers": 2,
  "vocab_size": 16,
  "num_attention_heads": 2,
  "head_dim": 4,
  "intermediate_size": 8,
  "moe_intermediate_size": 8,
  "num_experts": 2,
  "num_experts_per_token": 1,
  "num_shared_experts": 1,
  "first_k_dense_replace": 1,
  "q_lora_rank": 4,
  "kv_lora_rank": 4,
  "qk_nope_head_dim": 4,
  "qk_rope_head_dim": 2,
  "v_head_dim": 4,
  "raon_mhc_streams": 2,
  "activation_situ_beta": 4,
  "activation_situ_linear_beta": 8,
  "rda_config": {
    "num_heads": 2,
    "head_dim": 4,
    "conv_kernel_size": 4,
    "gate_lower_bound": -5,
    "rda_layers": [1],
    "mla_layers": [2]
  },
  "reasoning_effort_steering": {
    "default": "high",
    "alpha": {"high": 0.05},
    "layers": [1]
  }
}`

const miniJSON = `{
  "hidden_size": 2560,
  "num_hidden_layers": 25,
  "vocab_size": 259840,
  "num_attention_heads": 40,
  "head_dim": 128,
  "intermediate_size": 12032,
  "moe_intermediate_size": 1088,
  "num_experts": 128,
  "num_experts_per_token": 6,
  "num_shared_experts": 1,
  "first_k_dense_replace": 1,
  "q_lora_rank": 576,
  "kv_lora_rank": 512,
  "qk_nope_head_dim": 128,
  "qk_rope_head_dim": 64,
  "v_head_dim": 128,
  "rda_config": {
    "num_heads": 40,
    "head_dim": 128,
    "conv_kernel_size": 4,
    "gate_lower_bound": -5,
    "rda_layers": [1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19, 21, 22, 23],
    "mla_layers": [4, 8, 12, 16, 20, 24, 25]
  },
  "reasoning_effort_steering": {
    "default": "high",
    "alpha": {"none": 0, "low": 0.3, "medium": 0.1, "high": 0.05, "xhigh": 0.02, "max": 0},
    "layers": [12, 14, 16, 18, 20]
  }
}`

func TestHelmert(t *testing.T) {
	got := helmertValues(2)
	s := float32(1 / math.Sqrt(2))
	if len(got) != 2 || math.Abs(float64(got[0]-s)) > 1e-6 || math.Abs(float64(got[1]+s)) > 1e-6 {
		t.Fatalf("helmert %v", got)
	}
	c := chartValues(2)
	if math.Abs(float64(c[0]-0.75)) > 1e-6 || math.Abs(float64(c[1]-0.25)) > 1e-6 || math.Abs(float64(c[3]-0.75)) > 1e-6 {
		t.Fatalf("chart %v", c)
	}
}

func TestMiniLayerMap(t *testing.T) {
	cfg, err := parseConfig([]byte(miniJSON))
	if err != nil {
		t.Fatal(err)
	}
	var linear, full int
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		if cfg.linear(i) {
			linear++
		} else {
			full++
		}
	}
	if linear != 18 || full != 7 {
		t.Fatalf("linear %d mla %d", linear, full)
	}
	if !cfg.linear(0) || cfg.linear(3) || cfg.linear(24) || !cfg.linear(22) {
		t.Fatal("1-based layer ids were read as 0-based")
	}
	if cfg.moe(0) || !cfg.moe(1) {
		t.Fatal("dense replacement did not keep layer 0 dense")
	}
	if !cfg.steered(12) || cfg.steered(13) {
		t.Fatalf("steering layers %+v", cfg.Steering.Layers)
	}
	if math.Abs(float64(cfg.EffortAlpha-0.05)) > 1e-6 {
		t.Fatalf("effort alpha %v", cfg.EffortAlpha)
	}
	if cfg.MHCStreams != 4 || cfg.MHCPostFactor != 2 {
		t.Fatalf("streams %d factor %v", cfg.MHCStreams, cfg.MHCPostFactor)
	}
}

func TestParseRejects(t *testing.T) {
	cases := []struct {
		old, neu, want string
	}{
		{`"num_hidden_layers": 2`, `"num_hidden_layers": 2, "rope_parameters": {"rope_theta": 10000}`, "rope_parameters"},
		{`"num_hidden_layers": 2`, `"num_hidden_layers": 2, "num_nextn_predict_layers": 1`, "num_nextn_predict_layers"},
		{`"conv_kernel_size": 4`, `"conv_kernel_size": 4, "full_rank_gate": false`, "full-rank"},
		{`"num_hidden_layers": 2`, `"num_hidden_layers": 2, "use_grouped_topk": true`, "grouped"},
	}
	for _, tc := range cases {
		raw := strings.Replace(tinyJSON, tc.old, tc.neu, 1)
		_, err := parseConfig([]byte(raw))
		if err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Fatalf("replace %q: %v", tc.want, err)
		}
	}
}

func TestArchitectureRegistered(t *testing.T) {
	if !base.Registered("Raon1MiniForCausalLM") {
		t.Fatal("Raon1MiniForCausalLM is not registered")
	}
}

func TestTinyForward(t *testing.T) {
	skipIfNoMLX(t)
	cfg, err := parseConfig([]byte(tinyJSON))
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: cfg}
	if err := m.LoadWeights(tinyTensors(cfg)); err != nil {
		t.Fatal(err)
	}
	caches := m.NewCaches()
	if _, ok := caches[0].(*cache.RecurrentCache); !ok {
		t.Fatal("layer 0 cache")
	}
	if _, ok := caches[1].(*cache.KVCache); !ok {
		t.Fatal("layer 1 cache")
	}

	b := &batch.Batch{
		InputIDs:     mlx.FromValues([]int32{1, 2}, 1, 2),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{2},
	}
	logits := m.Unembed(m.Forward(b, caches))
	evalStep(t, logits, caches)
	if got, want := logits.Dims(), []int{1, 2, cfg.VocabSize}; !sameInts(got, want) {
		t.Fatalf("prefill logits %v, want %v", got, want)
	}

	b.InputIDs = mlx.FromValues([]int32{3}, 1, 1)
	b.SeqOffsets = []int32{2}
	b.SeqQueryLens = []int32{1}
	logits = m.Unembed(m.Forward(b, caches))
	evalStep(t, logits, caches)
	if got, want := logits.Dims(), []int{1, 1, cfg.VocabSize}; !sameInts(got, want) {
		t.Fatalf("decode logits %v, want %v", got, want)
	}
}

func evalStep(t *testing.T, logits *mlx.Array, caches []cache.Cache) {
	t.Helper()
	flat := mlx.Contiguous(logits, false)
	outs := []*mlx.Array{flat}
	for _, c := range caches {
		outs = append(outs, c.State()...)
	}
	mlx.Eval(outs...)
	for i, v := range flat.Floats() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logits[%d]=%v", i, v)
		}
	}
}

func tinyTensors(cfg *Config) map[string]*mlx.Array {
	tensors := map[string]*mlx.Array{}
	put := func(name string, shape ...int) {
		tensors[name] = mlx.Zeros(mlx.DTypeFloat32, shape...)
	}
	ones := func(name string, shape ...int) {
		tensors[name] = mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, shape...), 1)
	}
	scalar := func(name string) {
		tensors[name] = mlx.FromValue(float32(0))
	}
	h := cfg.HiddenSize
	heads, dim := cfg.RDA.NumHeads, cfg.RDA.HeadDim
	proj := heads * dim
	n := cfg.MHCStreams
	width := n * h
	zrows := (n - 1) * (n - 1)
	put("model.embed_tokens.weight", cfg.VocabSize, h)
	ones("model.norm.weight", h)
	put("lm_head.weight", cfg.VocabSize, h)
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		p := fmt.Sprintf("model.layers.%d", i)
		ones(p+".input_layernorm.weight", h)
		ones(p+".post_attention_layernorm.weight", h)
		for _, mix := range []string{p + ".self_attn_raon_mhc", p + ".mlp_raon_mhc"} {
			put(mix+".phi_pre", n, width)
			put(mix+".phi_post", n, width)
			put(mix+".res.phi_z", zrows, width)
			put(mix+".b_pre", n)
			put(mix+".b_post", n)
			put(mix+".res.b_z", zrows)
			scalar(mix + ".alpha_pre")
			scalar(mix + ".alpha_post")
			scalar(mix + ".res.alpha_z")
			scalar(mix + ".res.eta")
		}
		if cfg.linear(i) {
			a := p + ".self_attn"
			for _, name := range []string{"q_proj", "k_proj", "v_proj", "g_proj", "o_proj"} {
				put(a+"."+name+".weight", proj, h)
			}
			put(a+".f_a_proj.weight", 4, h)
			put(a+".f_b_proj.weight", proj, 4)
			put(a+".b_proj.weight", heads, h)
			put(a+".rda_w_proj.weight", heads, h)
			put(a+".qkv_conv1d.weight", 3*proj, cfg.RDA.ConvKernel, 1)
			put(a+".A_log", heads)
			put(a+".dt_bias", proj)
			ones(a+".o_norm.weight", dim)
		} else {
			a := p + ".self_attn"
			nope, extra := cfg.QKNopeHeadDim, cfg.QKRopeHeadDim
			kv, v := cfg.KVLoraRank, cfg.VHeadDim
			ah := cfg.NumAttentionHeads
			put(a+".q_a_proj.weight", cfg.QLoraRank, h)
			ones(a+".q_a_layernorm.weight", cfg.QLoraRank)
			put(a+".q_b_proj.weight", ah*(nope+extra), cfg.QLoraRank)
			put(a+".kv_a_proj_with_mqa.weight", kv+extra, h)
			ones(a+".kv_a_layernorm.weight", kv)
			put(a+".kv_b_proj.weight", ah*(nope+v), kv)
			if cfg.outputGate() {
				put(a+".g_proj.weight", ah*v, h)
			}
			put(a+".o_proj.weight", h, ah*v)
		}
		if cfg.moe(i) {
			e, inter := cfg.NumExperts, cfg.MoEIntermediateSize
			put(p+".moe.gate.weight", e, h)
			put(p+".moe.gate.e_score_correction_bias", e)
			put(p+".moe.switch_mlp.gate_proj.weight", e, inter, h)
			put(p+".moe.switch_mlp.up_proj.weight", e, inter, h)
			put(p+".moe.switch_mlp.down_proj.weight", e, h, inter)
			if cfg.NumSharedExperts > 0 {
				s := inter * cfg.NumSharedExperts
				put(p+".moe.shared_experts.gate_proj.weight", s, h)
				put(p+".moe.shared_experts.up_proj.weight", s, h)
				put(p+".moe.shared_experts.down_proj.weight", h, s)
			}
			if cfg.steered(i) {
				ones(p+".moe.reasoning_effort_steering", h)
			}
		} else {
			inter := cfg.IntermediateSize
			put(p+".mlp.gate_proj.weight", inter, h)
			put(p+".mlp.up_proj.weight", inter, h)
			put(p+".mlp.down_proj.weight", h, inter)
		}
	}
	return tensors
}

func sameInts(got, want []int) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if got[i] != want[i] {
			return false
		}
	}
	return true
}
