// Package raon1 is the Raon 1 Mini text model for MLX.
// The class name on disk is Raon1MiniForCausalLM (model_type raon1_mini).
// The forward follows the reference ops for the four-stream mix, the
// per-dimension delta, and low-rank attention.
package raon1

import (
	"fmt"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/models/nn"
	"github.com/ollama/ollama/x/tokenizer"
)

func init() {
	base.Register("Raon1MiniForCausalLM", NewModel)
}

// Model is one Raon stack: an embedding repeated across the mix streams,
// then a mean over those streams.
type Model struct {
	Embed  nn.EmbeddingLayer
	Layers []*Layer
	Norm   *nn.RMSNorm
	LMHead nn.LinearLayer
	Config *Config
	tok    *tokenizer.Tokenizer
}

// Layer is one decoder step. Attention and the MLP each have their own mixer.
type Layer struct {
	Input, Post *nn.RMSNorm
	AttnMHC     *mhc
	MLPMHC      *mhc
	RDA         *rda
	MLA         *mla
	MoE         *sparseMoE
	MLP         *mlp
}

func NewModel(root *model.Root) (base.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, err
	}
	if cfg.QuantBits > 0 {
		if cfg.QuantGroupSize <= 0 {
			cfg.QuantGroupSize = 64
		}
		if cfg.QuantMode == "" {
			cfg.QuantMode = "affine"
		}
	} else if qt := root.QuantType(); qt != "" {
		cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode = model.QuantizationParams(qt)
		if gs := root.GroupSize(); gs > 0 {
			cfg.QuantGroupSize = gs
		}
	} else {
		cfg.QuantGroupSize, cfg.QuantBits, cfg.QuantMode = model.QuantizationParams("")
	}
	cfg.TensorQuant = root.AllTensorQuant()
	qfields := model.QuantConfigFields{
		QuantGroupSize: &cfg.QuantGroupSize,
		QuantBits:      &cfg.QuantBits,
		QuantMode:      &cfg.QuantMode,
		TensorQuant:    cfg.TensorQuant,
	}
	model.ApplyQuantizationFromConfig(configData, &qfields)
	cfg.TensorQuant = qfields.TensorQuant

	tokData, err := root.Manifest.ReadConfig("tokenizer.json")
	if err != nil {
		return nil, fmt.Errorf("load tokenizer config: %w", err)
	}
	tokConfig := &tokenizer.TokenizerConfig{ConfigJSON: configData}
	if gen, err := root.Manifest.ReadConfig("generation_config.json"); err == nil {
		tokConfig.GenerationConfigJSON = gen
	}
	if tc, err := root.Manifest.ReadConfig("tokenizer_config.json"); err == nil {
		tokConfig.TokenizerConfigJSON = tc
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(tokData, tokConfig)
	if err != nil {
		return nil, fmt.Errorf("parse tokenizer: %w", err)
	}

	m := &Model{
		Layers: make([]*Layer, cfg.NumHiddenLayers),
		Config: cfg,
		tok:    tok,
	}
	for i := range m.Layers {
		m.Layers[i] = &Layer{}
	}
	return m, nil
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Cache) *mlx.Array {
	cfg := m.Config
	if len(caches) != len(m.Layers) {
		panic("raon1: cache count does not match layers")
	}
	h := m.Embed.Forward(b.InputIDs)
	stream := mlx.Tile(mlx.ExpandDims(h, 2), []int32{1, 1, int32(cfg.MHCStreams), 1})
	for i, layer := range m.Layers {
		stream = layer.Forward(stream, b, caches[i])
	}
	mean := mlx.Mean(stream.AsType(mlx.DTypeFloat32), 2, false)
	return m.Norm.Forward(mean.AsType(m.Norm.Weight.DType()), cfg.RMSNormEps)
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	return m.LMHead.Forward(x)
}

func (m *Model) NumLayers() int { return len(m.Layers) }

func (m *Model) MaxContextLength() int { return m.Config.MaxPositionEmbeddings }

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) NewCaches() []cache.Cache {
	cfg := m.Config
	out := make([]cache.Cache, len(m.Layers))
	proj := cfg.RDA.NumHeads * cfg.RDA.HeadDim
	for i := range out {
		if cfg.linear(i) {
			out[i] = cache.NewRecurrentCache(int32(cfg.RDA.ConvKernel-1), int32(3*proj), int32(cfg.RDA.NumHeads), int32(cfg.RDA.HeadDim), int32(cfg.RDA.HeadDim))
		} else {
			out[i] = cache.NewKVCache()
		}
	}
	return out
}

func (l *Layer) Forward(stream *mlx.Array, b *batch.Batch, c cache.Cache) *mlx.Array {
	B, T := stream.Dim(0), stream.Dim(1)
	n, H := stream.Dim(2), stream.Dim(3)
	rows := stream.Reshape(B*T, n, H)

	pre, post, residual := l.AttnMHC.route(rows)
	x := l.Input.Forward(l.AttnMHC.aggregate(rows, pre), 0).Reshape(B, T, H)
	var branch *mlx.Array
	if l.RDA != nil {
		branch = l.RDA.Forward(x, b, c)
	} else {
		branch = l.MLA.Forward(x, b, c)
	}
	rows = l.AttnMHC.mix(rows, branch.Reshape(B*T, H), post, residual)

	pre, post, residual = l.MLPMHC.route(rows)
	x = l.Post.Forward(l.MLPMHC.aggregate(rows, pre), 0).Reshape(B, T, H)
	if l.MoE != nil {
		branch = l.MoE.Forward(x)
	} else {
		branch = l.MLP.Forward(x)
	}
	return l.MLPMHC.mix(rows, branch.Reshape(B*T, H), post, residual).Reshape(B, T, n, H)
}
