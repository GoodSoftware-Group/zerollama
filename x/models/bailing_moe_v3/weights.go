package bailing_moe_v3

import (
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/models/nn"
)

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	cfg := m.Config
	linears := model.NewLinearFactory(tensors, cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)

	embed := model.MakeEmbeddingLayer(tensors, "model.word_embeddings", cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)
	if embed == nil {
		embed = model.MakeEmbeddingLayer(tensors, "model.embed_tokens", cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)
	}
	if embed == nil {
		return fmt.Errorf("missing embedding weight")
	}
	m.Embed = embed

	norm := tensors["model.norm.weight"]
	if norm == nil {
		return fmt.Errorf("missing final norm weight")
	}
	m.Norm = nn.NewRMSNorm(norm, cfg.RMSNormEps)

	if cfg.TieWordEmbeddings {
		m.LMHead = embed.AsLinear()
	} else if head := linears.Make("lm_head"); head != nil {
		m.LMHead = head
	} else {
		return fmt.Errorf("missing lm_head weight")
	}

	for i := range m.Layers {
		if err := m.loadLayer(tensors, linears, i); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) loadLayer(tensors map[string]*mlx.Array, linears model.LinearFactory, i int) error {
	cfg := m.Config
	p := fmt.Sprintf("model.layers.%d", i)
	layer := m.Layers[i]

	inW := tensors[p+".input_layernorm.weight"]
	postW := tensors[p+".post_attention_layernorm.weight"]
	if inW == nil || postW == nil {
		return fmt.Errorf("layer %d: missing norms", i)
	}
	layer.InputNorm = nn.NewRMSNorm(inW, cfg.RMSNormEps)
	layer.PostNorm = nn.NewRMSNorm(postW, cfg.RMSNormEps)

	if cfg.kdaLayer(i) {
		attn, err := loadKDA(tensors, linears, p+".attention", cfg)
		if err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
		layer.KDA = attn
	} else {
		attn, err := loadMLA(tensors, linears, p+".attention", cfg)
		if err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
		layer.MLA = attn
	}

	if cfg.moeLayer(i) {
		moe, err := loadMoE(linears, tensors, p+".mlp", cfg, SwigluLimit(cfg.ExpertSwigluLimit, i), SwigluLimit(cfg.ShareExpertSwigluLimit, i))
		if err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
		layer.MoE = moe
	} else {
		mlp, err := loadMLP(linears, p+".mlp", 0)
		if err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
		layer.Dense = mlp
	}
	return nil
}

func loadMLP(linears model.LinearFactory, prefix string, limit float32) (*clampedMLP, error) {
	mlp := &clampedMLP{
		Gate:  linears.Make(prefix + ".gate_proj"),
		Up:    linears.Make(prefix + ".up_proj"),
		Down:  linears.Make(prefix + ".down_proj"),
		Limit: limit,
	}
	if mlp.Gate == nil || mlp.Up == nil || mlp.Down == nil {
		return nil, fmt.Errorf("missing dense mlp at %s", prefix)
	}
	return mlp, nil
}

func loadMoE(linears model.LinearFactory, tensors map[string]*mlx.Array, prefix string, cfg *Config, expertLimit, shareLimit float32) (*sparseMoE, error) {
	moe := &sparseMoE{
		Gate:       linears.Make(prefix + ".gate"),
		ExpertBias: tensors[prefix+".gate.expert_bias"],
		GateE:      linears.Make(prefix + ".switch_mlp.gate_proj"),
		UpE:        linears.Make(prefix + ".switch_mlp.up_proj"),
		DownE:      linears.Make(prefix + ".switch_mlp.down_proj"),
		Limit:      expertLimit,
		NumExperts: cfg.NumExperts,
		TopK:       cfg.NumExpertsPerTok,
		NGroup:     cfg.NGroup,
		TopkGroup:  cfg.TopkGroup,
		Scale:      cfg.RoutedScalingFactor,
		Hidden:     cfg.HiddenSize,
	}
	if moe.Gate == nil || moe.GateE == nil || moe.UpE == nil || moe.DownE == nil {
		return nil, fmt.Errorf("missing moe weights at %s", prefix)
	}
	if moe.TopK <= 0 {
		return nil, fmt.Errorf("num_experts_per_tok must be positive")
	}
	shared, err := loadMLP(linears, prefix+".shared_experts", shareLimit)
	if err != nil {
		return nil, err
	}
	moe.Shared = shared
	return moe, nil
}

func loadKDA(tensors map[string]*mlx.Array, linears model.LinearFactory, prefix string, cfg *Config) (*kdaAttention, error) {
	a := &kdaAttention{
		QProj:      linears.Make(prefix + ".q_proj"),
		KProj:      linears.Make(prefix + ".k_proj"),
		VProj:      linears.Make(prefix + ".v_proj"),
		FProj:      linears.Make(prefix + ".f_proj"),
		BProj:      linears.Make(prefix + ".b_proj"),
		GProj:      linears.Make(prefix + ".g_proj"),
		OProj:      linears.Make(prefix + ".o_proj"),
		LowerBound: cfg.KDALowerBound,
	}
	if a.QProj == nil || a.KProj == nil || a.VProj == nil || a.FProj == nil || a.BProj == nil || a.GProj == nil || a.OProj == nil {
		return nil, fmt.Errorf("missing KDA projections")
	}
	ow := tensors[prefix+".o_norm.weight"]
	if ow == nil {
		return nil, fmt.Errorf("missing o_norm")
	}
	a.ONorm = nn.NewRMSNorm(ow, cfg.RMSNormEps)

	aLog := tensors[prefix+".A_log"]
	dt := tensors[prefix+".dt_bias"]
	if aLog == nil || dt == nil {
		return nil, fmt.Errorf("missing A_log or dt_bias")
	}
	h := int(cfg.NumAttentionHeads)
	d := int(cfg.HeadDim)
	a.AExp = mlx.Exp(aLog.AsType(mlx.DTypeFloat32).Reshape(h, 1))
	a.DtBias = dt.AsType(mlx.DTypeFloat32).Reshape(1, 1, h, d)

	var err error
	if a.QConv, err = loadConv(tensors[prefix+".q_conv1d.weight"]); err != nil {
		return nil, err
	}
	if a.KConv, err = loadConv(tensors[prefix+".k_conv1d.weight"]); err != nil {
		return nil, err
	}
	if a.VConv, err = loadConv(tensors[prefix+".v_conv1d.weight"]); err != nil {
		return nil, err
	}
	mlx.Eval(a.AExp, a.DtBias)
	return a, nil
}

func loadConv(w *mlx.Array) (*nn.Conv1d, error) {
	w = sanitizeConvWeight(w)
	if w == nil || w.NumDims() != 2 {
		return nil, fmt.Errorf("conv1d weight must be 2D after sanitization")
	}
	kernel := mlx.ExpandDims(w, 2)
	return nn.NewConv1d(kernel, nil, 1, 0, 1, int32(w.Dim(0))), nil
}

func loadMLA(tensors map[string]*mlx.Array, linears model.LinearFactory, prefix string, cfg *Config) (*mlaAttention, error) {
	a := &mlaAttention{
		GProj: linears.Make(prefix + ".g_proj"),
		Dense: linears.Make(prefix + ".dense"),
		KVA:   linears.Make(prefix + ".kv_a_proj_with_mqa"),
	}
	if cfg.QLoraRank == nil {
		a.QProj = linears.Make(prefix + ".q_proj")
		if a.QProj == nil {
			return nil, fmt.Errorf("missing q_proj")
		}
	} else {
		a.QA = linears.Make(prefix + ".q_a_proj")
		a.QB = linears.Make(prefix + ".q_b_proj")
		qw := tensors[prefix+".q_a_layernorm.weight"]
		if a.QA == nil || a.QB == nil || qw == nil {
			return nil, fmt.Errorf("missing q_a/q_b projections")
		}
		a.QANorm = nn.NewRMSNorm(qw, cfg.RMSNormEps)
	}
	nw := tensors[prefix+".kv_a_layernorm.weight"]
	kvb := tensors[prefix+".kv_b_proj.weight"]
	if a.GProj == nil || a.Dense == nil || a.KVA == nil || nw == nil || kvb == nil {
		return nil, fmt.Errorf("missing MLA projections")
	}
	a.KVANorm = nn.NewRMSNorm(nw, cfg.RMSNormEps)

	embed, unembed, err := splitKVB(kvb, cfg.NumAttentionHeads, cfg.QKNopeHeadDim, cfg.VHeadDim)
	if err != nil {
		return nil, err
	}
	a.EmbedQ = nn.NewMultiLinear(embed)
	a.Unembed = nn.NewMultiLinear(unembed)
	mlx.Eval(embed, unembed)
	return a, nil
}

// splitKVB splits kv_b [heads*(nope+v), kv] into embed_q [H, kv, nope]
// and unembed_out [H, v, kv], matching mlx-lm's sanitize.
func splitKVB(w *mlx.Array, heads, nope, vDim int32) (embedQ, unembed *mlx.Array, err error) {
	if w == nil || w.NumDims() != 2 {
		return nil, nil, fmt.Errorf("kv_b_proj weight must be 2D")
	}
	if nope <= 0 || vDim <= 0 || heads <= 0 {
		return nil, nil, fmt.Errorf("qk_nope_head_dim, v_head_dim, and heads must be positive")
	}
	kv := w.Dim(1)
	want := int(heads * (nope + vDim))
	if w.Dim(0) != want {
		return nil, nil, fmt.Errorf("kv_b_proj rows %d, want %d", w.Dim(0), want)
	}
	shaped := w.Reshape(int(heads), int(nope+vDim), kv)
	wk := sliceAxis(shaped, 1, 0, int(nope))
	embedQ = mlx.Transpose(wk, 0, 2, 1)
	unembed = sliceAxis(shaped, 1, int(nope), int(nope+vDim))
	return embedQ, unembed, nil
}
