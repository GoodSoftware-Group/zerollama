package raon1

import (
	"fmt"
	"strings"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/models/nn"
)

// modelFactory builds linears from the checkpoint tensors.
type modelFactory = model.LinearFactory

func (m *Model) LoadWeights(tensors map[string]*mlx.Array) error {
	cfg := m.Config
	if len(m.Layers) != cfg.NumHiddenLayers {
		m.Layers = make([]*Layer, cfg.NumHiddenLayers)
	}
	for i := range m.Layers {
		if m.Layers[i] == nil {
			m.Layers[i] = &Layer{}
		}
	}
	linears := model.NewLinearFactory(tensors, cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)

	embed := model.MakeEmbeddingLayer(tensors, "model.embed_tokens", cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode, cfg.TensorQuant)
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
	} else {
		head, err := makeScaled(linears, tensors, "lm_head")
		if err != nil {
			return err
		}
		m.LMHead = head
	}

	for i := range m.Layers {
		if err := m.loadLayer(tensors, linears, i); err != nil {
			return err
		}
	}
	return nil
}

func (m *Model) loadLayer(tensors map[string]*mlx.Array, linears modelFactory, i int) error {
	cfg := m.Config
	p := fmt.Sprintf("model.layers.%d", i)
	inW := tensors[p+".input_layernorm.weight"]
	postW := tensors[p+".post_attention_layernorm.weight"]
	if inW == nil || postW == nil {
		return fmt.Errorf("layer %d: missing norms", i)
	}
	layer := m.Layers[i]
	layer.Input = nn.NewRMSNorm(inW, cfg.RMSNormEps)
	layer.Post = nn.NewRMSNorm(postW, cfg.RMSNormEps)

	var err error
	if layer.AttnMHC, err = loadMHC(tensors, p+".self_attn_raon_mhc", cfg); err != nil {
		return fmt.Errorf("layer %d: %w", i, err)
	}
	if layer.MLPMHC, err = loadMHC(tensors, p+".mlp_raon_mhc", cfg); err != nil {
		return fmt.Errorf("layer %d: %w", i, err)
	}
	if cfg.linear(i) {
		if layer.RDA, err = loadRDA(tensors, linears, p+".self_attn", cfg); err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
	} else if layer.MLA, err = loadMLA(tensors, linears, p+".self_attn", cfg); err != nil {
		return fmt.Errorf("layer %d: %w", i, err)
	}
	if cfg.moe(i) {
		if layer.MoE, err = loadMoE(tensors, linears, p+".moe", cfg, cfg.steered(i)); err != nil {
			return fmt.Errorf("layer %d: %w", i, err)
		}
	} else if layer.MLP, err = loadMLP(tensors, linears, p+".mlp", cfg, cfg.IntermediateSize); err != nil {
		return fmt.Errorf("layer %d: %w", i, err)
	}
	return nil
}

func loadMLP(tensors map[string]*mlx.Array, linears modelFactory, path string, cfg *Config, intermediate int) (*mlp, error) {
	gate, err := makeScaled(linears, tensors, path+".gate_proj")
	if err != nil {
		return nil, err
	}
	up, err := makeScaled(linears, tensors, path+".up_proj")
	if err != nil {
		return nil, err
	}
	down, err := makeScaled(linears, tensors, path+".down_proj")
	if err != nil {
		return nil, err
	}
	if gate.OutputDim() != int32(intermediate) || up.OutputDim() != int32(intermediate) {
		return nil, fmt.Errorf("%s intermediate %d, want %d", path, gate.OutputDim(), intermediate)
	}
	return &mlp{Gate: gate, Up: up, Down: down, GateCap: cfg.SituBeta, UpCap: cfg.SituLinearBeta}, nil
}

func loadMoE(tensors map[string]*mlx.Array, linears modelFactory, path string, cfg *Config, steered bool) (*sparseMoE, error) {
	// The mini pack stores gate, up, and down separately. A merged gate_up
	// bank is a different layout.
	if tensors[path+".switch_mlp.gate_proj.weight"] == nil && tensors[path+".switch_mlp.gate_up_proj.weight"] != nil {
		return nil, fmt.Errorf("%s stores a merged gate_up bank", path)
	}
	n := cfg.NumExperts
	gate, err := makeScaled(linears, tensors, path+".gate")
	if err != nil {
		return nil, err
	}
	gateE, err := makeExpert(linears, tensors, path+".switch_mlp.gate_proj", n)
	if err != nil {
		return nil, err
	}
	upE, err := makeExpert(linears, tensors, path+".switch_mlp.up_proj", n)
	if err != nil {
		return nil, err
	}
	downE, err := makeExpert(linears, tensors, path+".switch_mlp.down_proj", n)
	if err != nil {
		return nil, err
	}
	moe := &sparseMoE{
		Gate: gate, Bias: tensors[path+".gate.e_score_correction_bias"],
		GateE: gateE, UpE: upE, DownE: downE,
		TopK: nExperts(cfg.NumExpertsPerTok), Scale: cfg.RoutedScaling, Hidden: cfg.HiddenSize,
		GateCap: cfg.SituBeta, UpCap: cfg.SituLinearBeta, Renorm: cfg.renormalize(),
	}
	if moe.Bias == nil {
		return nil, fmt.Errorf("missing %s.gate.e_score_correction_bias", path)
	}
	if cfg.NumSharedExperts > 0 {
		shared, err := loadMLP(tensors, linears, path+".shared_experts", cfg, cfg.MoEIntermediateSize*cfg.NumSharedExperts)
		if err != nil {
			return nil, err
		}
		moe.Shared = shared
	}
	if steered {
		steer := tensors[path+".reasoning_effort_steering"]
		if steer == nil {
			return nil, fmt.Errorf("missing %s.reasoning_effort_steering", path)
		}
		moe.Steer = steer
		moe.Alpha = cfg.EffortAlpha
	}
	return moe, nil
}

func nExperts(k int) int {
	if k < 1 {
		return 1
	}
	return k
}

func makeScaled(linears modelFactory, tensors map[string]*mlx.Array, path string) (nn.LinearLayer, error) {
	layer := linears.Make(path)
	if layer == nil {
		return nil, fmt.Errorf("missing %s", path)
	}
	layer = attachRawScale(layer, tensors, path)
	if err := requireNVFP4Scale(layer, path); err != nil {
		return nil, err
	}
	return layer, nil
}

func makeExpert(linears modelFactory, tensors map[string]*mlx.Array, path string, n int) (nn.LinearLayer, error) {
	layer := linears.Make(path)
	if layer == nil {
		return nil, fmt.Errorf("missing %s", path)
	}
	layer = attachExpertScale(layer, tensors, path, n)
	if err := requireNVFP4Scale(layer, path); err != nil {
		return nil, err
	}
	if leading(layer) != n {
		return nil, fmt.Errorf("%s experts %d, want %d", path, leading(layer), n)
	}
	return layer, nil
}

// Dense linears multiply the checkpoint global scale after the quantized matmul.
func attachRawScale(layer nn.LinearLayer, tensors map[string]*mlx.Array, path string) nn.LinearLayer {
	ql, ok := layer.(*nn.QuantizedLinear)
	if !ok || ql == nil || ql.GlobalScale != nil {
		return layer
	}
	if s := tensors[path+".global_scale"]; s != nil {
		ql.GlobalScale = s.AsType(mlx.DTypeFloat32)
	}
	return layer
}

// Routed experts hand the checkpoint global scale to gather_qmm, which
// divides by 448*6. Multiplying by that constant first makes every expert
// 2688× too large and the model emits word salad.
func attachExpertScale(layer nn.LinearLayer, tensors map[string]*mlx.Array, path string, n int) nn.LinearLayer {
	ql, ok := layer.(*nn.QuantizedLinear)
	if !ok || ql == nil {
		return layer
	}
	gs := tensors[path+".global_scale"]
	if gs == nil {
		gs = tensors[path+".weight.global_scale"]
	}
	if gs == nil {
		gs = tensors[path+".weight_scale_2"]
	}
	if gs == nil {
		return layer
	}
	flat := mlx.Reshape(gs.AsType(mlx.DTypeFloat32), int32(gs.Size()))
	ql.GlobalScale = model.PrepareGatherQMMGlobalScale(flat, n)
	return ql
}

func requireNVFP4Scale(layer nn.LinearLayer, path string) error {
	ql, ok := layer.(*nn.QuantizedLinear)
	if !ok || ql == nil || !strings.EqualFold(ql.Mode, "nvfp4") || ql.GlobalScale != nil {
		return nil
	}
	return fmt.Errorf("%s is nvfp4 without a global scale", path)
}

func leading(layer nn.LinearLayer) int {
	switch w := layer.(type) {
	case *nn.Linear:
		if w != nil && w.Weight != nil {
			return w.Weight.Dim(0)
		}
	case *nn.QuantizedLinear:
		if w != nil && w.Weight != nil {
			return w.Weight.Dim(0)
		}
	}
	return 0
}
