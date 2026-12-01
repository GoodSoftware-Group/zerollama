package inkling2

import (
	"math"
	"testing"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
)

func skipIfNoMLX(t *testing.T) {
	t.Helper()
	if err := mlx.CheckInit(); err != nil {
		t.Skipf("MLX not available: %v", err)
	}
}

func TestMiniSchedule(t *testing.T) {
	ids := []int{0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22}
	cfg := &Config{
		NumHiddenLayers: 24,
		LocalLayerIDs:   ids,
		LayersPerBlock:  6,
		Loop:            &LoopConfig{CoreStart: 6, CoreEnd: 18, NumPasses: 3, GateRank: 64},
	}
	visits := cfg.visits()
	if len(visits) != 48 {
		t.Fatalf("mini visits %d, want 48", len(visits))
	}
	if visits[6] != 6 || visits[18] != 6 || visits[30] != 6 || visits[42] != 18 {
		t.Fatalf("loop slots %v", visits)
	}
	var full []int
	for i := 0; i < 24; i++ {
		if !cfg.sliding(i) {
			full = append(full, i)
		}
	}
	want := []int{5, 11, 17, 23}
	if len(full) != len(want) {
		t.Fatalf("full layers %v", full)
	}
	for i := range want {
		if full[i] != want[i] {
			t.Fatalf("full layers %v", full)
		}
	}
}

func TestParseNestedLoop(t *testing.T) {
	raw := []byte(`{
		"architectures": ["Inkling2LoopForConditionalGeneration"],
		"model_type": "inkling2_loop",
		"text_config": {
			"hidden_size": 32,
			"num_hidden_layers": 2,
			"vocab_size": 32,
			"num_attention_heads": 4,
			"num_key_value_heads": 2,
			"head_dim": 8,
			"d_rel": 4,
			"rel_extent": 8,
			"sliding_window_size": 4,
			"local_layer_ids": [0],
			"sconv_kernel_size": 4,
			"intermediate_size": 32,
			"n_routed_experts": 2,
			"num_experts_per_tok": 1,
			"n_layers_per_attn_res_block": 1,
			"loop_config": {"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 4}
		}
	}`)
	cfg, err := parseConfig(raw)
	if err != nil {
		t.Fatal(err)
	}
	if len(cfg.visits()) != 3 {
		t.Fatalf("visits %v", cfg.visits())
	}
	if cfg.LogFloor != 0 && cfg.LogAlpha == 0 {
		t.Fatal("alpha default wiped an explicit floor")
	}
	if !cfg.sliding(0) || cfg.sliding(1) {
		t.Fatalf("sliding map failed")
	}
}

func TestArchitectureRegistered(t *testing.T) {
	if !base.Registered("Inkling2LoopForConditionalGeneration") {
		t.Fatal("Inkling2LoopForConditionalGeneration is not registered")
	}
}

func TestBandedMask(t *testing.T) {
	skipIfNoMLX(t)
	rel := mlx.FromValues([]float32{1, 0}, 1, 1, 1, 2)
	proj := mlx.FromValues([]float32{1, 2, 3, 4, 5, 6, 7, 8}, 2, 4)
	mask := mlx.Contiguous(bandedMask(rel, proj, 0, 3, 0, 4, mlx.DTypeFloat32), false)
	mlx.Eval(mask)
	got := mask.Floats()
	// Query at 0 against keys 0,1,2. Only distance 0 is visible and reads bin 0.
	if len(got) != 3 || math.Abs(float64(got[0]-1)) > 1e-4 || got[1] > -1e20 || got[2] > -1e20 {
		t.Fatalf("causal mask %v", got)
	}
	mask = mlx.Contiguous(bandedMask(rel, proj, 2, 3, 2, 4, mlx.DTypeFloat32), false)
	mlx.Eval(mask)
	got = mask.Floats()
	// Query at 2, window 2: distance 2 is masked, distance 1 reads bin 1, distance 0 reads bin 0.
	if len(got) != 3 || got[0] > -1e20 || math.Abs(float64(got[1]-2)) > 1e-4 || math.Abs(float64(got[2]-1)) > 1e-4 {
		t.Fatalf("window mask %v", got)
	}
}

func TestTinyForward(t *testing.T) {
	skipIfNoMLX(t)
	cfg := tinyConfig()
	m := &Model{Config: cfg, Layers: make([]*Layer, cfg.NumHiddenLayers)}
	if err := m.LoadWeights(tinyTensors(cfg)); err != nil {
		t.Fatal(err)
	}
	b := &batch.Batch{
		InputIDs:     mlx.FromValues([]int32{3}, 1, 1),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{1},
	}
	logits := m.Unembed(m.Forward(b, m.NewCaches()))
	mlx.Eval(logits)
	if got, want := logits.Dims(), []int{1, 1, cfg.UnpaddedVocab}; !sameInts(got, want) {
		t.Fatalf("logits %v, want %v", got, want)
	}
	for i, v := range logits.Floats() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logits[%d]=%v", i, v)
		}
	}
	// A second token replays the core and reads the conv tails.
	b.InputIDs = mlx.FromValues([]int32{4}, 1, 1)
	logits = m.Unembed(m.Forward(b, m.NewCaches()))
	// The cache above was dropped. Reuse one cache across both steps.
	caches := m.NewCaches()
	// The runner pins model weights before the prefill sweep. Conv tails are not weights.
	for _, arr := range mlx.Collect(m) {
		mlx.Pin(arr)
	}
	b.InputIDs = mlx.FromValues([]int32{3}, 1, 1)
	mlx.Eval(m.Forward(b, caches))
	// Prefill sweeps unpinned intermediates before decode. Conv tails must survive.
	mlx.Sweep()
	b.InputIDs = mlx.FromValues([]int32{4}, 1, 1)
	logits = m.Unembed(m.Forward(b, caches))
	mlx.Eval(logits)
	for i, v := range logits.Floats() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("decode logits[%d]=%v", i, v)
		}
	}
}

func tinyConfig() *Config {
	cfg := &Config{
		HiddenSize:        32,
		NumHiddenLayers:   2,
		VocabSize:         32,
		UnpaddedVocab:     30,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           8,
		DRel:              4,
		RelExtent:         8,
		SlidingWindow:     4,
		LocalLayerIDs:     []int{0},
		SConvKernel:       4,
		IntermediateSize:  32,
		NumExperts:        2,
		NumExpertsPerTok:  1,
		RouteScale:        1,
		LayersPerBlock:    1,
		GateCap:           4,
		UpCap:             8,
		FinalLogitSoftcap: 5,
		QKClip:            8,
		RelClip:           4,
		LogFloor:          4,
		LogAlpha:          0.1,
		RMSNormEps:        1e-6,
		Loop:              &LoopConfig{CoreStart: 1, CoreEnd: 2, NumPasses: 2, GateRank: 4},
	}
	cfg.applyDefaults()
	return cfg
}

func tinyTensors(cfg *Config) map[string]*mlx.Array {
	tensors := map[string]*mlx.Array{}
	put := func(name string, shape ...int) {
		tensors[name] = mlx.Zeros(mlx.DTypeFloat32, shape...)
	}
	ones := func(name string, shape ...int) {
		tensors[name] = mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, shape...), 1)
	}
	h := cfg.HiddenSize
	put(textPrefix+".embed_tokens.weight", cfg.VocabSize, h)
	ones(textPrefix+".embed_norm.weight", h)
	ones(textPrefix+".norm.weight", h)
	ones(textPrefix+".final_input.query", h)
	core := cfg.Loop.CoreEnd - cfg.Loop.CoreStart
	ones(textPrefix+".message_queries", core, 4, h)
	put(headPrefix+".weight", cfg.VocabSize, h)
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		p := textPrefix + ".layers." + string(rune('0'+i))
		sliding := cfg.sliding(i)
		heads, kv, dim := cfg.attnShape(sliding)
		_, extent := cfg.windowExtent(sliding)
		if sliding {
			ones(p+".input_layernorm.weight", h)
		} else {
			ones(p+".q_input_layernorm.weight", h)
			ones(p+".k_input_layernorm.weight", h)
			ones(p+".v_input_layernorm.weight", h)
		}
		ones(p+".post_attention_layernorm.weight", h)
		if i > 0 {
			q := 1
			if !sliding {
				q = 3
			}
			ones(p+".attention_input.query", q, h)
		}
		ones(p+".mlp_input.query", h)
		a := p + ".self_attn"
		put(a+".q_proj.weight", heads*dim, h)
		put(a+".k_proj.weight", kv*dim, h)
		put(a+".v_proj.weight", kv*dim, h)
		put(a+".r_proj.weight", heads*cfg.DRel, h)
		put(a+".o_proj.weight", h, heads*dim)
		put(a+".gate_proj.weight", heads*dim, h)
		put(a+".sink_proj.weight", heads, h)
		ones(a+".q_scale", heads, dim)
		ones(a+".rel_scale", heads, cfg.DRel)
		put(a+".rel_proj", cfg.DRel, extent)
		k := cfg.SConvKernel
		if sliding {
			put(a+".k_sconv.conv.weight", kv*dim, k, 1)
			put(a+".v_sconv.conv.weight", kv*dim, k, 1)
		} else {
			put(a+".k_sconv.static_weight", k, kv*dim)
			put(a+".v_sconv.static_weight", k, kv*dim)
			put(a+".k_sconv.weight_proj.weight", kv*k, h)
			put(a+".v_sconv.weight_proj.weight", kv*k, h)
		}
		put(p+".attn_sconv.conv.weight", h, k, 1)
		put(p+".mlp_sconv.conv.weight", h, k, 1)
		put(p+".mlp.gate_weight", cfg.NumExperts, h)
		put(p+".mlp.e_score_correction_bias", cfg.NumExperts)
		put(p+".mlp.switch_mlp.gate_proj.weight", cfg.NumExperts, cfg.IntermediateSize, h)
		put(p+".mlp.switch_mlp.up_proj.weight", cfg.NumExperts, cfg.IntermediateSize, h)
		put(p+".mlp.switch_mlp.down_proj.weight", cfg.NumExperts, h, cfg.IntermediateSize)
		if cfg.Loop != nil && i >= cfg.Loop.CoreStart && i < cfg.Loop.CoreEnd {
			for _, name := range []string{"attn", "k", "v", "mlp"} {
				put(p+".controllers."+name+".down_weight", cfg.Loop.GateRank, 2*h)
				put(p+".controllers."+name+".forget_weight", h, cfg.Loop.GateRank)
				put(p+".controllers."+name+".gain_weight", h, cfg.Loop.GateRank)
			}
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
