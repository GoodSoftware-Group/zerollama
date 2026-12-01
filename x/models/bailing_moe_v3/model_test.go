package bailing_moe_v3

import (
	"math"
	"strings"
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

func TestIsKDALayer(t *testing.T) {
	mla := map[int]bool{5: true, 11: true, 17: true, 23: true, 29: true, 35: true, 41: true}
	var kda, full int
	for i := 0; i < 42; i++ {
		got := IsKDALayer(i, 6, 42)
		if got == mla[i] {
			t.Fatalf("layer %d: KDA=%v, MLA table=%v", i, got, mla[i])
		}
		if got {
			kda++
		} else {
			full++
		}
	}
	if kda != 35 || full != 7 {
		t.Fatalf("Ling-3.2-air body is 35 KDA + 7 MLA, got %d + %d", kda, full)
	}

	// Tail past a whole number of groups is MLA, same as mlx-lm.
	for i, wantKDA := range map[int]bool{0: true, 1: true, 2: true, 3: false, 4: true, 7: false, 8: false, 9: false} {
		if got := IsKDALayer(i, 4, 10); got != wantKDA {
			t.Fatalf("layer %d group 4 of 10: KDA=%v, want %v", i, got, wantKDA)
		}
	}
}

func TestSwigluLimit(t *testing.T) {
	zero := 0.0
	four := 4.0
	list := []*float64{nil, &zero, &four}
	if SwigluLimit(list, 0) != 0 || SwigluLimit(list, 1) != 0 || SwigluLimit(list, 2) != 4 || SwigluLimit(list, 3) != 0 {
		t.Fatalf("limits = %v %v %v %v", SwigluLimit(list, 0), SwigluLimit(list, 1), SwigluLimit(list, 2), SwigluLimit(list, 3))
	}
}

func TestParseConfigNulls(t *testing.T) {
	cfg, err := parseConfig([]byte(`{
		"hidden_size": 2560,
		"num_hidden_layers": 42,
		"num_attention_heads": 32,
		"vocab_size": 157184,
		"q_lora_rank": null,
		"kda_lower_bound": -5,
		"kda_safe_gate": true,
		"no_kda_lora": true,
		"layer_group_size": 6,
		"expert_swiglu_limit_list": [0, null, 4]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.QLoraRank != nil {
		t.Fatal("null q_lora_rank should stay unset")
	}
	if cfg.KDALowerBound == nil || *cfg.KDALowerBound != -5 {
		t.Fatalf("lower bound %#v", cfg.KDALowerBound)
	}
	if !cfg.kdaLayer(0) || cfg.kdaLayer(5) {
		t.Fatal("parsed group size did not select KDA vs MLA")
	}
	if SwigluLimit(cfg.ExpertSwigluLimit, 0) != 0 || SwigluLimit(cfg.ExpertSwigluLimit, 2) != 4 {
		t.Fatal("clamp list did not parse")
	}
	if cfg.RMSNormEps != 1e-6 || cfg.LayerGroupSize != 6 {
		t.Fatalf("defaults eps=%v group=%d", cfg.RMSNormEps, cfg.LayerGroupSize)
	}
}

func TestArchitectureRegistered(t *testing.T) {
	if !base.Registered("BailingMoeV3ForCausalLM") {
		t.Fatal("BailingMoeV3ForCausalLM is not registered")
	}
}

func TestSplitKVBLayout(t *testing.T) {
	skipIfNoMLX(t)
	const heads, nope, vDim, kv = 2, 4, 4, 8
	raw := make([]float32, heads*(nope+vDim)*kv)
	for i := range raw {
		raw[i] = float32(i + 1)
	}
	w := mlx.FromValues(raw, heads*(nope+vDim), kv)
	embed, unembed, err := splitKVB(w, heads, nope, vDim)
	if err != nil {
		t.Fatal(err)
	}
	embed = mlx.Contiguous(embed, false)
	unembed = mlx.Contiguous(unembed, false)
	mlx.Eval(embed, unembed)
	if got, want := embed.Dims(), []int{heads, kv, nope}; !sameInts(got, want) {
		t.Fatalf("embed_q %v, want %v", got, want)
	}
	if got, want := unembed.Dims(), []int{heads, vDim, kv}; !sameInts(got, want) {
		t.Fatalf("unembed %v, want %v", got, want)
	}
	// embed[h, k, n] is the pre-swap value at [h, n, k].
	got := embed.Floats()
	const h, k, n = 0, 1, 0
	idx := (h*kv+k)*nope + n
	src := (h*(nope+vDim)+n)*kv + k
	if got[idx] != raw[src] {
		t.Fatalf("embed_q[%d,%d,%d]=%v, want %v", h, k, n, got[idx], raw[src])
	}
}

func TestTinyForward(t *testing.T) {
	skipIfNoMLX(t)
	const (
		hidden   = 32
		heads    = 4
		headDim  = 8
		nope     = 4
		rope     = 4
		vDim     = 4
		kvRank   = 8
		vocab    = 16
		experts  = 4
		topK     = 2
		inter    = 16
		moeInter = 32
	)
	lower := float32(-5)
	cfg := &Config{
		HiddenSize:            hidden,
		IntermediateSize:      inter,
		NumHiddenLayers:       2,
		NumAttentionHeads:     heads,
		HeadDim:               headDim,
		VocabSize:             vocab,
		MaxPositionEmbeddings: 128,
		RMSNormEps:            1e-6,
		RopeTheta:             10000,
		LayerGroupSize:        2,
		KVLoraRank:            kvRank,
		QKNopeHeadDim:         nope,
		QKRopeHeadDim:         rope,
		VHeadDim:              vDim,
		ShortConvKernelSize:   4,
		KDALowerBound:         &lower,
		NumExperts:            experts,
		NumExpertsPerTok:      topK,
		NGroup:                2,
		TopkGroup:             1,
		RoutedScalingFactor:   1.5,
		MoeIntermediateSize:   moeInter,
		NumSharedExperts:      1,
		FirstKDenseReplace:    1,
		QuantGroupSize:        32,
		QuantBits:             4,
		QuantMode:             "affine",
	}
	m := &Model{Config: cfg, Layers: []*Layer{{}, {}}}
	tensors := map[string]*mlx.Array{}
	put := func(name string, shape ...int) {
		tensors[name] = mlx.Zeros(mlx.DTypeFloat32, shape...)
	}
	proj := heads * headDim
	put("model.word_embeddings.weight", vocab, hidden)
	put("model.norm.weight", hidden)
	put("lm_head.weight", vocab, hidden)
	for i := 0; i < 2; i++ {
		p := "model.layers." + string(rune('0'+i))
		put(p+".input_layernorm.weight", hidden)
		put(p+".post_attention_layernorm.weight", hidden)
		if cfg.kdaLayer(i) {
			for _, name := range []string{"q_proj", "k_proj", "v_proj", "f_proj", "g_proj", "o_proj"} {
				put(p+".attention."+name+".weight", proj, hidden)
			}
			put(p+".attention.b_proj.weight", heads, hidden)
			put(p+".attention.o_norm.weight", headDim)
			put(p+".attention.A_log", heads)
			put(p+".attention.dt_bias", proj)
			for _, name := range []string{"q_conv1d", "k_conv1d", "v_conv1d"} {
				put(p+".attention."+name+".weight", proj, 1, 4)
			}
		} else {
			put(p+".attention.q_proj.weight", heads*(nope+rope), hidden)
			put(p+".attention.g_proj.weight", heads, hidden)
			put(p+".attention.dense.weight", hidden, heads*vDim)
			put(p+".attention.kv_a_proj_with_mqa.weight", kvRank+rope, hidden)
			put(p+".attention.kv_a_layernorm.weight", kvRank)
			put(p+".attention.kv_b_proj.weight", heads*(nope+vDim), kvRank)
		}
		if cfg.moeLayer(i) {
			put(p+".mlp.gate.weight", experts, hidden)
			put(p+".mlp.gate.expert_bias", experts)
			put(p+".mlp.switch_mlp.gate_proj.weight", experts, moeInter, hidden)
			put(p+".mlp.switch_mlp.up_proj.weight", experts, moeInter, hidden)
			put(p+".mlp.switch_mlp.down_proj.weight", experts, hidden, moeInter)
			put(p+".mlp.shared_experts.gate_proj.weight", moeInter, hidden)
			put(p+".mlp.shared_experts.up_proj.weight", moeInter, hidden)
			put(p+".mlp.shared_experts.down_proj.weight", hidden, moeInter)
		} else {
			put(p+".mlp.gate_proj.weight", inter, hidden)
			put(p+".mlp.up_proj.weight", inter, hidden)
			put(p+".mlp.down_proj.weight", hidden, inter)
		}
	}
	for _, name := range []string{
		"model.layers.1.mlp.switch_mlp.gate_proj.weight",
		"model.layers.1.mlp.switch_mlp.up_proj.weight",
		"model.layers.1.mlp.switch_mlp.down_proj.weight",
	} {
		q, scales, biases := mlx.Quantize(tensors[name], 32, 4, "affine")
		tensors[name] = q
		base := strings.TrimSuffix(name, ".weight")
		tensors[base+".scales"] = scales
		if biases != nil {
			tensors[base+".biases"] = biases
		}
	}
	if err := m.LoadWeights(tensors); err != nil {
		t.Fatal(err)
	}
	b := &batch.Batch{
		InputIDs:     mlx.FromValues([]int32{3}, 1, 1),
		SeqOffsets:   []int32{0},
		SeqQueryLens: []int32{1},
	}
	logits := m.Unembed(m.Forward(b, m.NewCaches()))
	mlx.Eval(logits)
	if got, want := logits.Dims(), []int{1, 1, vocab}; !sameInts(got, want) {
		t.Fatalf("logits %v, want %v", got, want)
	}
	for i, v := range logits.Floats() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("logits[%d]=%v", i, v)
		}
	}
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
