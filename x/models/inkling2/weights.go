package inkling2

import (
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/models/nn"
)

const (
	textPrefix = "language_model.model"
	headPrefix = "language_model.lm_head"
)

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	cfg := m.Config
	linears := model.NewLinearFactory(tensors, cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)

	embed := model.MakeEmbeddingLayer(tensors, textPrefix+".embed_tokens", cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)
	if embed == nil {
		return fmt.Errorf("missing embedding weight")
	}
	m.Embed = embed
	normW := tensors[textPrefix+".embed_norm.weight"]
	if normW == nil {
		return fmt.Errorf("missing embed norm")
	}
	m.EmbedNorm = nn.NewRMSNorm(normW, cfg.RMSNormEps)

	finalW := tensors[textPrefix+".norm.weight"]
	if finalW == nil {
		return fmt.Errorf("missing final norm")
	}
	m.Norm = nn.NewRMSNorm(finalW, cfg.RMSNormEps)
	query := tensors[textPrefix+".final_input.query"]
	if query == nil {
		return fmt.Errorf("missing final mix query")
	}
	m.FinalQuery = query
	if cfg.Loop != nil {
		mq := tensors[textPrefix+".message_queries"]
		if mq == nil {
			return fmt.Errorf("missing message queries")
		}
		m.MessageQueries = mq
	}

	head := linears.Make(headPrefix)
	if head == nil {
		return fmt.Errorf("missing lm_head weight")
	}
	m.LMHead = head

	for i := 0; i < cfg.NumHiddenLayers; i++ {
		layer, err := m.loadLayer(tensors, linears, i)
		if err != nil {
			return err
		}
		m.Layers[i] = layer
	}
	return nil
}

func (m *Model) loadLayer(tensors map[string]*mlx.Array, linears model.LinearFactory, i int) (*Layer, error) {
	cfg := m.Config
	p := fmt.Sprintf("%s.layers.%d", textPrefix, i)
	sliding := cfg.sliding(i)
	heads, kv, dim := cfg.attnShape(sliding)
	window, extent := cfg.windowExtent(sliding)
	layer := &Layer{
		Sliding:  sliding,
		Boundary: cfg.LayersPerBlock > 0 && i%cfg.LayersPerBlock == 0,
	}

	var err error
	if sliding {
		if layer.Input, err = loadNorm(tensors, p+".input_layernorm.weight", cfg.RMSNormEps); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
	} else {
		if layer.QNorm, err = loadNorm(tensors, p+".q_input_layernorm.weight", cfg.RMSNormEps); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if layer.KNorm, err = loadNorm(tensors, p+".k_input_layernorm.weight", cfg.RMSNormEps); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if layer.VNorm, err = loadNorm(tensors, p+".v_input_layernorm.weight", cfg.RMSNormEps); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
	}
	if layer.Post, err = loadNorm(tensors, p+".post_attention_layernorm.weight", cfg.RMSNormEps); err != nil {
		return nil, fmt.Errorf("layer %d: %w", i, err)
	}
	if i > 0 {
		q := tensors[p+".attention_input.query"]
		if q == nil {
			return nil, fmt.Errorf("layer %d: missing attention mix query", i)
		}
		layer.AttnQuery = q
	}
	mq := tensors[p+".mlp_input.query"]
	if mq == nil {
		return nil, fmt.Errorf("layer %d: missing mlp mix query", i)
	}
	layer.MLPQuery = mq

	attn, err := loadAttention(tensors, linears, p+".self_attn", sliding, heads, kv, dim, cfg.DRel, extent, window, cfg.SConvKernel)
	if err != nil {
		return nil, fmt.Errorf("layer %d: %w", i, err)
	}
	layer.Attn = attn

	aw, err := mustTensor(tensors, p+".attn_sconv.conv.weight")
	if err != nil {
		return nil, fmt.Errorf("layer %d: %w", i, err)
	}
	mw, err := mustTensor(tensors, p+".mlp_sconv.conv.weight")
	if err != nil {
		return nil, fmt.Errorf("layer %d: %w", i, err)
	}
	layer.AttnConv = &shortConv{Weight: asDepthwise(aw), Kernel: cfg.SConvKernel, Slot: 2}
	layer.MLPConv = &shortConv{Weight: asDepthwise(mw), Kernel: cfg.SConvKernel, Slot: 3}

	moe, err := loadMoE(tensors, linears, p+".mlp", cfg)
	if err != nil {
		return nil, fmt.Errorf("layer %d: %w", i, err)
	}
	layer.MoE = moe

	if cfg.Loop != nil && i >= cfg.Loop.CoreStart && i < cfg.Loop.CoreEnd {
		ctrls := &messageCtrls{}
		if ctrls.Attn, err = loadController(tensors, p+".controllers.attn"); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if ctrls.K, err = loadController(tensors, p+".controllers.k"); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if ctrls.V, err = loadController(tensors, p+".controllers.v"); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		if ctrls.MLP, err = loadController(tensors, p+".controllers.mlp"); err != nil {
			return nil, fmt.Errorf("layer %d: %w", i, err)
		}
		layer.Ctrls = ctrls
	}
	return layer, nil
}

func loadAttention(tensors map[string]*mlx.Array, linears model.LinearFactory, p string, sliding bool, heads, kv, dim, dRel, extent, window, kernel int) (*attention, error) {
	a := &attention{
		Sliding:   sliding,
		Heads:     heads,
		KVHeads:   kv,
		HeadDim:   dim,
		RelDim:    dRel,
		RelExtent: extent,
		Window:    window,
	}
	var err error
	if a.Q, err = mustLinear(linears, p+".q_proj"); err != nil {
		return nil, err
	}
	if a.K, err = mustLinear(linears, p+".k_proj"); err != nil {
		return nil, err
	}
	if a.V, err = mustLinear(linears, p+".v_proj"); err != nil {
		return nil, err
	}
	if a.R, err = mustLinear(linears, p+".r_proj"); err != nil {
		return nil, err
	}
	if a.O, err = mustLinear(linears, p+".o_proj"); err != nil {
		return nil, err
	}
	if a.Gate, err = mustLinear(linears, p+".gate_proj"); err != nil {
		return nil, err
	}
	if a.Sink, err = mustLinear(linears, p+".sink_proj"); err != nil {
		return nil, err
	}
	if a.QScale, err = mustTensor(tensors, p+".q_scale"); err != nil {
		return nil, err
	}
	if a.RelScale, err = mustTensor(tensors, p+".rel_scale"); err != nil {
		return nil, err
	}
	if a.RelProj, err = mustTensor(tensors, p+".rel_proj"); err != nil {
		return nil, err
	}
	if a.RelProj.Dim(0) != dRel || a.RelProj.Dim(1) != extent {
		return nil, fmt.Errorf("rel_proj %v, want [%d %d]", a.RelProj.Dims(), dRel, extent)
	}
	if sliding {
		kw, err := mustTensor(tensors, p+".k_sconv.conv.weight")
		if err != nil {
			return nil, err
		}
		vw, err := mustTensor(tensors, p+".v_sconv.conv.weight")
		if err != nil {
			return nil, err
		}
		a.KShort = &shortConv{Weight: asDepthwise(kw), Kernel: kernel, Slot: 0}
		a.VShort = &shortConv{Weight: asDepthwise(vw), Kernel: kernel, Slot: 1}
	} else {
		ks, err := mustTensor(tensors, p+".k_sconv.static_weight")
		if err != nil {
			return nil, err
		}
		vs, err := mustTensor(tensors, p+".v_sconv.static_weight")
		if err != nil {
			return nil, err
		}
		kp, err := mustLinear(linears, p+".k_sconv.weight_proj")
		if err != nil {
			return nil, err
		}
		vp, err := mustLinear(linears, p+".v_sconv.weight_proj")
		if err != nil {
			return nil, err
		}
		a.KDyn = &dynamicConv{Static: ks, Proj: kp, Kernel: kernel, Heads: kv, Slot: 0}
		a.VDyn = &dynamicConv{Static: vs, Proj: vp, Kernel: kernel, Heads: kv, Slot: 1}
	}
	return a, nil
}

func loadMoE(tensors map[string]*mlx.Array, linears model.LinearFactory, p string, cfg *Config) (*sparseMoE, error) {
	w := tensors[p+".gate_weight"]
	if w == nil {
		return nil, fmt.Errorf("missing %s.gate_weight", p)
	}
	moe := &sparseMoE{
		Gate:    nn.NewLinear(w, nil),
		Bias:    tensors[p+".e_score_correction_bias"],
		TopK:    cfg.NumExpertsPerTok,
		Scale:   cfg.RouteScale,
		Hidden:  cfg.HiddenSize,
		GateCap: cfg.GateCap,
		UpCap:   cfg.UpCap,
	}
	var err error
	if moe.GateE, err = mustLinear(linears, p+".switch_mlp.gate_proj"); err != nil {
		return nil, err
	}
	if moe.UpE, err = mustLinear(linears, p+".switch_mlp.up_proj"); err != nil {
		return nil, err
	}
	if moe.DownE, err = mustLinear(linears, p+".switch_mlp.down_proj"); err != nil {
		return nil, err
	}
	n := cfg.NumExperts
	moe.GateE = prepareExpert(moe.GateE, tensors, p+".switch_mlp.gate_proj", n)
	moe.UpE = prepareExpert(moe.UpE, tensors, p+".switch_mlp.up_proj", n)
	moe.DownE = prepareExpert(moe.DownE, tensors, p+".switch_mlp.down_proj", n)
	return moe, nil
}

func loadController(tensors map[string]*mlx.Array, p string) (*controller, error) {
	down, err := mustTensor(tensors, p+".down_weight")
	if err != nil {
		return nil, err
	}
	forget, err := mustTensor(tensors, p+".forget_weight")
	if err != nil {
		return nil, err
	}
	gain, err := mustTensor(tensors, p+".gain_weight")
	if err != nil {
		return nil, err
	}
	return &controller{
		Down:   nn.NewLinear(down, nil),
		Forget: nn.NewLinear(forget, nil),
		Gain:   nn.NewLinear(gain, nil),
	}, nil
}

func prepareExpert(layer nn.LinearLayer, tensors map[string]*mlx.Array, path string, n int) nn.LinearLayer {
	ql, ok := layer.(*nn.QuantizedLinear)
	if !ok || ql == nil {
		return layer
	}
	gs, _ := model.ReadGlobalScale(tensors, path+".weight")
	if gs == nil && ql.GlobalScale != nil {
		gs = model.ToMLXGlobalScale(ql.GlobalScale)
	}
	if gs != nil {
		ql.GlobalScale = model.PrepareGatherQMMGlobalScale(gs, n)
	}
	return ql
}

func loadNorm(tensors map[string]*mlx.Array, key string, eps float32) (*nn.RMSNorm, error) {
	w, err := mustTensor(tensors, key)
	if err != nil {
		return nil, err
	}
	return nn.NewRMSNorm(w, eps), nil
}

func mustTensor(tensors map[string]*mlx.Array, key string) (*mlx.Array, error) {
	t := tensors[key]
	if t == nil {
		return nil, fmt.Errorf("missing %s", key)
	}
	return t, nil
}

func mustLinear(f model.LinearFactory, path string) (nn.LinearLayer, error) {
	l := f.Make(path)
	if l == nil {
		return nil, fmt.Errorf("missing %s.weight", path)
	}
	return l, nil
}
