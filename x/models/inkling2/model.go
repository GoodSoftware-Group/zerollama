// Package inkling2 is the Inkling 2 Mini text loop for MLX.
// The class name on disk is Inkling2LoopForConditionalGeneration
// (model_type inkling2_loop). Vision tokens and the MTP draft are not
// applied by this forward.
package inkling2

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/models/nn"
	"github.com/ollama/ollama/x/tokenizer"
)

func init() {
	base.Register("Inkling2LoopForConditionalGeneration", NewModel)
}

type Model struct {
	Embed          nn.EmbeddingLayer
	EmbedNorm      *nn.RMSNorm
	Layers         []*Layer
	MessageQueries *mlx.Array
	FinalQuery     *mlx.Array
	Norm           *nn.RMSNorm
	LMHead         nn.LinearLayer
	Config         *Config
	tok            *tokenizer.Tokenizer
}

type Layer struct {
	Sliding, Boundary   bool
	Input               *nn.RMSNorm
	QNorm, KNorm, VNorm *nn.RMSNorm
	Post                *nn.RMSNorm
	AttnQuery           *mlx.Array
	MLPQuery            *mlx.Array
	Ctrls               *messageCtrls
	Attn                *attention
	MoE                 *sparseMoE
	AttnConv, MLPConv   *shortConv
}

type messageCtrls struct {
	Attn, K, V, MLP *controller
}

type controller struct {
	Down, Forget, Gain nn.LinearLayer
}

type attention struct {
	Sliding                   bool
	Heads, KVHeads, HeadDim   int
	RelDim, RelExtent, Window int
	Q, K, V, R, O, Gate, Sink nn.LinearLayer
	QScale, RelScale, RelProj *mlx.Array
	KShort, VShort            *shortConv
	KDyn, VDyn                *dynamicConv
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
	return m, nil
}

func (m *Model) Forward(b *batch.Batch, caches []cache.Cache) *mlx.Array {
	cfg := m.Config
	h := m.Embed.Forward(b.InputIDs)
	h = m.EmbedNorm.Forward(h.AsType(m.EmbedNorm.Weight.DType()), cfg.RMSNormEps)
	visits := cfg.visits()
	if len(caches) != len(visits) {
		panic(fmt.Sprintf("inkling2: %d caches for %d layer visits", len(caches), len(visits)))
	}
	var blocks []*mlx.Array
	var prelude *mlx.Array
	var preludeBlocks []*mlx.Array
	var bank *mlx.Array
	loop := cfg.Loop
	for visit, index := range visits {
		if loop != nil && index == loop.CoreStart {
			if visit == index {
				prelude = h
				preludeBlocks = append([]*mlx.Array{}, blocks...)
			} else {
				start := len(preludeBlocks) + 1
				states := []*mlx.Array{}
				if start < len(blocks) {
					states = append(states, blocks[start:]...)
				}
				states = append(states, h)
				bank = rmsStack(states, cfg.RMSNormEps)
				h = prelude
				blocks = append([]*mlx.Array{}, preludeBlocks...)
			}
		}
		var messages *mlx.Array
		if bank != nil && loop != nil && index < loop.CoreEnd {
			off := index - loop.CoreStart
			query := sliceAxis(m.MessageQueries, 0, off, off+1).Squeeze(0)
			messages = attendMessages(query, bank)
		}
		vc, _ := caches[visit].(*visitCache)
		if vc == nil {
			panic("inkling2: layer visit cache has the wrong type")
		}
		h = m.Layers[index].Forward(h, &blocks, messages, vc, cfg)
	}
	mixed := mixResidual(blocks, h, m.FinalQuery, cfg.normalizeValues(), cfg.RMSNormEps)
	h = takeState(mixed, 0)
	return m.Norm.Forward(h.AsType(m.Norm.Weight.DType()), cfg.RMSNormEps)
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array {
	logits := m.LMHead.Forward(x.AsType(mlx.DTypeFloat32)).AsType(mlx.DTypeFloat32)
	if cap := m.Config.FinalLogitSoftcap; cap != 0 {
		c := mlx.FromValue(cap)
		logits = mlx.Mul(c, logits.Divide(c).Tanh())
	}
	// Drop the padded tail. Specials through the EOS id sit inside this prefix.
	n := m.Config.UnpaddedVocab
	if n > 0 && n < logits.Dim(logits.NumDims()-1) {
		logits = sliceAxis(logits, -1, 0, n)
	}
	return logits
}

func (m *Model) NumLayers() int { return len(m.Config.visits()) }

func (m *Model) MaxContextLength() int { return m.Config.MaxPositionEmbeddings }

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) NewCaches() []cache.Cache {
	visits := m.Config.visits()
	out := make([]cache.Cache, len(visits))
	for i := range out {
		out[i] = &visitCache{KVCache: cache.NewKVCache()}
	}
	return out
}

func (l *Layer) Forward(x *mlx.Array, blocks *[]*mlx.Array, messages *mlx.Array, cache *visitCache, cfg *Config) *mlx.Array {
	var mixed *mlx.Array
	if l.AttnQuery == nil {
		mixed = mlx.ExpandDims(x, 2)
	} else {
		mixed = mixResidual(*blocks, x, l.AttnQuery, cfg.normalizeValues(), cfg.RMSNormEps)
	}
	var attn *mlx.Array
	if l.Sliding && messages == nil {
		part := applyNorm(l.Input, takeState(mixed, 0), cfg.RMSNormEps)
		attn = l.Attn.Forward(part, nil, nil, cache, cfg)
	} else {
		norms := [3]*nn.RMSNorm{l.Input, l.Input, l.Input}
		if !l.Sliding {
			norms = [3]*nn.RMSNorm{l.QNorm, l.KNorm, l.VNorm}
		}
		parts := [3]*mlx.Array{}
		for i := 0; i < 3; i++ {
			part := takeState(mixed, i)
			if messages != nil {
				part = l.ctrl(i).Forward(part, takeState(messages, i), cfg.RMSNormEps)
			}
			parts[i] = applyNorm(norms[i], part, cfg.RMSNormEps)
		}
		attn = l.Attn.Forward(parts[0], parts[1], parts[2], cache, cfg)
	}
	var residual *mlx.Array
	if !l.Boundary {
		residual = x
	}
	out := l.AttnConv.apply(attn, residual, cache, mlx.DTypeFloat32)
	if l.Boundary {
		*blocks = append(*blocks, x)
	}
	hidden := takeState(mixResidual(*blocks, out, l.MLPQuery, cfg.normalizeValues(), cfg.RMSNormEps), 0)
	if messages != nil {
		hidden = l.Ctrls.MLP.Forward(hidden, takeState(messages, 3), cfg.RMSNormEps)
	}
	hidden = applyNorm(l.Post, hidden, cfg.RMSNormEps)
	y := l.MoE.Forward(hidden)
	return l.MLPConv.apply(y, out, cache, x.DType())
}

func (l *Layer) ctrl(i int) *controller {
	switch i {
	case 0:
		return l.Ctrls.Attn
	case 1:
		return l.Ctrls.K
	default:
		return l.Ctrls.V
	}
}

func (c *controller) Forward(x, message *mlx.Array, eps float32) *mlx.Array {
	f32 := mlx.DTypeFloat32
	pair := mlx.Concatenate([]*mlx.Array{
		mlx.RMSNormFn(x.AsType(f32), nil, eps),
		mlx.RMSNormFn(message.AsType(f32), nil, eps),
	}, -1)
	hidden := c.Down.Forward(pair.AsType(linearDtype(c.Down))).AsType(f32)
	forget := c.Forget.Forward(hidden.AsType(linearDtype(c.Forget))).AsType(f32).Tanh()
	gain := c.Gain.Forward(hidden.AsType(linearDtype(c.Gain))).AsType(f32).Tanh()
	return mlx.Add(
		mlx.Mul(mlx.Sub(mlx.FromValue(float32(1)), forget), x.AsType(f32)),
		mlx.Mul(gain, message.AsType(f32)),
	)
}

func (a *attention) Forward(x, keyIn, valueIn *mlx.Array, cache *visitCache, cfg *Config) *mlx.Array {
	if keyIn == nil {
		keyIn = x
	}
	if valueIn == nil {
		valueIn = x
	}
	k := a.K.Forward(keyIn)
	v := a.V.Forward(valueIn)
	if a.Sliding {
		k = a.KShort.apply(k, nil, cache, k.DType())
		v = a.VShort.apply(v, nil, cache, v.DType())
	} else {
		k = a.KDyn.apply(k, keyIn, nil, cache, k.DType())
		v = a.VDyn.apply(v, valueIn, nil, cache, v.DType())
	}
	q, k, v, r := a.prepare(x, k, v, cfg)
	if !a.Sliding && cfg.LogFloor > 0 {
		offset := 0
		if cache != nil && cache.KVCache != nil {
			offset = cache.Offset()
		}
		q, r = applyLogTau(q, r, offset, cfg.LogAlpha, cfg.LogFloor)
	}
	q = mlx.Transpose(q, 0, 2, 1, 3)
	k = mlx.Transpose(k, 0, 2, 1, 3)
	v = mlx.Transpose(v, 0, 2, 1, 3)
	if cache != nil && cache.KVCache != nil {
		hist := cache.Update(nil, k, v)
		k, v = hist.K(), hist.V()
	}
	b, lq := q.Dim(0), q.Dim(2)
	nKeys := k.Dim(2)
	mask := bandedMask(r, a.RelProj, nKeys-lq, nKeys, a.Window, a.RelExtent, q.DType())
	sinks := mlx.Transpose(a.Sink.Forward(x).Reshape(b, lq, a.Heads, 1), 0, 2, 1, 3)
	mask = mlx.Concatenate([]*mlx.Array{mask, sinks.AsType(mask.DType())}, -1)
	k = mlx.Concatenate([]*mlx.Array{k, mlx.Zeros(k.DType(), b, a.KVHeads, 1, a.HeadDim)}, 2)
	v = mlx.Concatenate([]*mlx.Array{v, mlx.Zeros(v.DType(), b, a.KVHeads, 1, v.Dim(3))}, 2)
	scale := float32(1 / math.Sqrt(float64(a.HeadDim)))
	out := mlx.FastScaledDotProductAttention(q, k, v, scale, "array", mask)
	out = mlx.Transpose(out, 0, 2, 1, 3).Reshape(b, lq, a.Heads*a.HeadDim)
	gate := mlx.Sigmoid(a.Gate.Forward(x).AsType(mlx.DTypeFloat32))
	out = mlx.Mul(out.AsType(mlx.DTypeFloat32), gate).AsType(x.DType())
	return a.O.Forward(out)
}

func (a *attention) prepare(x, k, v *mlx.Array, cfg *Config) (q, kk, vv, r *mlx.Array) {
	b, length := x.Dim(0), x.Dim(1)
	q = l2Clip(a.Q.Forward(x).Reshape(b, length, a.Heads, a.HeadDim), cfg.QKClip, a.QScale)
	kk = l2Clip(k.Reshape(b, length, a.KVHeads, a.HeadDim), cfg.QKClip, nil)
	vv = v.Reshape(b, length, a.KVHeads, a.HeadDim)
	if cfg.valueNorm() {
		vv = mlx.RMSNormFn(vv.AsType(mlx.DTypeFloat32), nil, cfg.RMSNormEps).AsType(vv.DType())
	}
	r = l2Clip(a.R.Forward(x).Reshape(b, length, a.Heads, a.RelDim), cfg.RelClip, a.RelScale)
	return q, kk, vv, r
}
