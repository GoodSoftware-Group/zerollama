// Package bailing_moe_v3 is the Ling hybrid (KDA + MLA) MoE for MLX.
// The class name on disk is BailingMoeV3ForCausalLM (model_type bailing_hybrid).
package bailing_moe_v3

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
	base.Register("BailingMoeV3ForCausalLM", NewModel)
}

type Model struct {
	Embed  nn.EmbeddingLayer
	Layers []*Layer
	Norm   *nn.RMSNorm
	LMHead nn.LinearLayer
	Config *Config
	tok    *tokenizer.Tokenizer
}

type Layer struct {
	InputNorm *nn.RMSNorm
	PostNorm  *nn.RMSNorm
	KDA       *kdaAttention
	MLA       *mlaAttention
	Dense     *clampedMLP
	MoE       *sparseMoE
}

type kdaAttention struct {
	QProj, KProj, VProj, FProj, BProj, GProj, OProj nn.LinearLayer
	QConv, KConv, VConv                             *nn.Conv1d
	ONorm                                           *nn.RMSNorm
	AExp                                            *mlx.Array
	DtBias                                          *mlx.Array
	LowerBound                                      *float32
}

type mlaAttention struct {
	QProj, QA, QB, GProj, Dense nn.LinearLayer
	QANorm                      *nn.RMSNorm
	KVA                         nn.LinearLayer
	KVANorm                     *nn.RMSNorm
	EmbedQ                      *nn.MultiLinear
	Unembed                     *nn.MultiLinear
}

type clampedMLP struct {
	Gate, Up, Down nn.LinearLayer
	Limit          float32
}

type sparseMoE struct {
	Gate              nn.LinearLayer
	ExpertBias        *mlx.Array
	Shared            *clampedMLP
	GateE, UpE, DownE nn.LinearLayer
	Limit             float32
	NumExperts        int32
	TopK              int32
	NGroup            int32
	TopkGroup         int32
	Scale             float32
	Hidden            int32
}

func NewModel(root *model.Root) (base.Model, error) {
	configData, err := root.Manifest.ReadConfig("config.json")
	if err != nil {
		return nil, fmt.Errorf("load config: %w", err)
	}
	cfg, err := parseConfig(configData)
	if err != nil {
		return nil, fmt.Errorf("parse config: %w", err)
	}
	if cfg.HiddenSize <= 0 || cfg.NumHiddenLayers <= 0 || cfg.NumAttentionHeads <= 0 || cfg.VocabSize <= 0 {
		return nil, fmt.Errorf("bailing config missing hidden size, layers, heads, or vocab")
	}
	if !flagOr(cfg.KDASafeGate, true) || !flagOr(cfg.NoKDALora, true) {
		return nil, fmt.Errorf("bailing KDA requires no_kda_lora and kda_safe_gate")
	}
	if cfg.NumExperts > 0 && (cfg.NGroup <= 0 || cfg.NumExperts%cfg.NGroup != 0) {
		return nil, fmt.Errorf("bailing num_experts %d is not divisible by n_group %d", cfg.NumExperts, cfg.NGroup)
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
	h := m.Embed.Forward(b.InputIDs)
	dims := b.InputIDs.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	for i, layer := range m.Layers {
		var c cache.Cache
		if caches != nil && i < len(caches) {
			c = caches[i]
		}
		h = layer.Forward(h, b, c, B, L, m.Config)
	}
	return m.Norm.Forward(h, m.Config.RMSNormEps)
}

func (m *Model) Unembed(x *mlx.Array) *mlx.Array { return m.LMHead.Forward(x) }

func (m *Model) NumLayers() int { return len(m.Layers) }

func (m *Model) MaxContextLength() int { return int(m.Config.MaxPositionEmbeddings) }

func (m *Model) Tokenizer() *tokenizer.Tokenizer { return m.tok }

func (m *Model) NewCaches() []cache.Cache {
	cfg := m.Config
	out := make([]cache.Cache, len(m.Layers))
	proj := cfg.NumAttentionHeads * cfg.HeadDim
	tail := cfg.ShortConvKernelSize - 1
	if tail < 0 {
		tail = 0
	}
	for i, layer := range m.Layers {
		if layer.KDA != nil {
			out[i] = cache.NewRecurrentCache(tail, 3*proj, cfg.NumAttentionHeads, cfg.HeadDim, cfg.HeadDim)
		} else {
			out[i] = cache.NewKVCache()
		}
	}
	return out
}

func (l *Layer) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache, B, L int32, cfg *Config) *mlx.Array {
	normed := l.InputNorm.Forward(x, cfg.RMSNormEps)
	var attn *mlx.Array
	if l.KDA != nil {
		attn = l.KDA.Forward(normed, b, c, B, L, cfg)
	} else {
		attn = l.MLA.Forward(normed, b, c, B, L, cfg)
	}
	h := mlx.Add(x, attn)
	post := l.PostNorm.Forward(h, cfg.RMSNormEps)
	var ff *mlx.Array
	if l.MoE != nil {
		ff = l.MoE.Forward(post)
	} else {
		ff = l.Dense.Forward(post)
	}
	return mlx.Add(h, ff)
}

func (a *kdaAttention) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache, B, L int32, cfg *Config) *mlx.Array {
	rc, ok := c.(*cache.RecurrentCache)
	if !ok || rc == nil {
		panic("bailing KDA layer requires a recurrent cache")
	}
	hist := rc.Get(b, x.DType())
	fwd := int(L)
	if len(b.SeqQueryLens) > 0 {
		fwd = int(b.SeqQueryLens[0])
	}
	splits := rc.SnapshotSplits(fwd)
	proj := cfg.NumAttentionHeads * cfg.HeadDim

	q, qStates := siluConv(b, a.QProj.Forward(x), a.QConv, sliceAxis(hist.ConvState(), -1, 0, int(proj)), splits)
	k, kStates := siluConv(b, a.KProj.Forward(x), a.KConv, sliceAxis(hist.ConvState(), -1, int(proj), int(2*proj)), splits)
	v, vStates := siluConv(b, a.VProj.Forward(x), a.VConv, sliceAxis(hist.ConvState(), -1, int(2*proj), int(3*proj)), splits)

	h := cfg.NumAttentionHeads
	d := cfg.HeadDim
	q = q.Reshape(int(B), int(L), int(h), int(d))
	k = k.Reshape(int(B), int(L), int(h), int(d))
	v = v.Reshape(int(B), int(L), int(h), int(d))
	q, k = normalizeQK(q, k)

	f32 := mlx.DTypeFloat32
	aMix := a.FProj.Forward(x).AsType(f32).Reshape(int(B), int(L), int(h), int(d))
	mixed := mlx.Add(aMix, a.DtBias)
	var g *mlx.Array
	if a.LowerBound != nil {
		g = mlx.Exp(mlx.MulScalar(mlx.Sigmoid(mlx.Mul(mixed, a.AExp)), *a.LowerBound))
	} else {
		g = mlx.Exp(mlx.Neg(mlx.Mul(mlx.Softplus(mixed), a.AExp)))
	}
	beta := mlx.Sigmoid(a.BProj.Forward(x).AsType(f32)).Reshape(int(B), int(L), int(h))

	y, dStates := scanGatedDelta(q.AsType(f32), k.AsType(f32), v.AsType(f32), g, beta, hist.DeltaState(), queryMask(b, L), splits)
	y = y.AsType(x.DType())

	packed := make([]*mlx.Array, len(qStates))
	for i := range qStates {
		packed[i] = mlx.Concatenate([]*mlx.Array{qStates[i], kStates[i], vStates[i]}, 2)
	}
	rc.Put(b, packed, dStates)

	y = a.ONorm.Forward(y, cfg.RMSNormEps)
	gate := mlx.Sigmoid(a.GProj.Forward(x)).Reshape(int(B), int(L), int(h), int(d))
	y = mlx.Mul(y, gate.AsType(y.DType()))
	return a.OProj.Forward(y.Reshape(int(B), int(L), int(h*d)))
}

func siluConv(b *batch.Batch, x *mlx.Array, conv *nn.Conv1d, prior *mlx.Array, splits []int) (*mlx.Array, []*mlx.Array) {
	opts := []nn.RecurrentOption{nn.WithRecurrentState(prior, nil)}
	if len(splits) > 0 {
		opts = append(opts, nn.WithSnapshotSplits(splits))
	}
	out, states := nn.CausalConv1D(b, x, conv, int(prior.Dim(1)), opts...)
	return mlx.SiLU(out), states
}

// normalizeQK matches mlx-lm recurrent.normalize_qk: eps is scaled by
// head_dim^-1 so it is applied inside the norm at the unscaled magnitude.
func normalizeQK(q, k *mlx.Array) (*mlx.Array, *mlx.Array) {
	dim := float64(q.Dim(q.NumDims() - 1))
	inv := float32(1 / math.Sqrt(dim))
	eps := float32(1e-6) * inv * inv
	q = mlx.MulScalar(mlx.RMSNormFn(q, nil, eps), inv*inv)
	k = mlx.MulScalar(mlx.RMSNormFn(k, nil, eps), inv)
	return q, k
}

func (a *mlaAttention) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache, B, L int32, cfg *Config) *mlx.Array {
	kc, ok := c.(*cache.KVCache)
	if !ok || kc == nil {
		panic("bailing MLA layer requires a KV cache")
	}
	h := cfg.NumAttentionHeads
	nope := cfg.QKNopeHeadDim
	ropeDim := cfg.QKRopeHeadDim
	kvRank := cfg.KVLoraRank
	vDim := cfg.VHeadDim

	var q *mlx.Array
	if a.QProj != nil {
		q = a.QProj.Forward(x)
	} else {
		q = a.QB.Forward(a.QANorm.Forward(a.QA.Forward(x), cfg.RMSNormEps))
	}
	q = q.Reshape(int(B), int(L), int(h), int(nope+ropeDim))
	q = mlx.Transpose(q, 0, 2, 1, 3)
	qNope := sliceLast(q, 0, nope)
	qRope := sliceLast(q, nope, nope+ropeDim)

	kv := a.KVA.Forward(x).Reshape(int(B), int(L), 1, int(kvRank+ropeDim))
	latent := a.KVANorm.Forward(sliceLast(kv, 0, kvRank), cfg.RMSNormEps)
	kRope := sliceLast(kv, kvRank, kvRank+ropeDim)
	latent = mlx.Transpose(latent, 0, 2, 1, 3)
	kRope = mlx.Transpose(kRope, 0, 2, 1, 3)

	offsets := seqOffsets(b, int(B))
	off := mlx.FromValues(offsets, len(offsets))
	traditional := cfg.ropeInterleave()
	qRope = mlx.RoPEWithBase(qRope, int(ropeDim), traditional, cfg.RopeTheta, 1, off)
	kRope = mlx.RoPEWithBase(kRope, int(ropeDim), traditional, cfg.RopeTheta, 1, off)

	hist := kc.Update(b, latent, kRope)
	kLatent := hist.K()
	kRopeFull := hist.V()

	scale := float32(1 / math.Sqrt(float64(nope+ropeDim)))
	kT := mlx.Transpose(kRopeFull, 0, 1, 3, 2)
	pe := mlx.Matmul(mlx.MulScalar(qRope, scale), kT)
	mask := nn.CausalMask().Intersect(nn.ArrayMask(pe))
	kLens := keyLens(b, int(B), L, offsets)

	var out *mlx.Array
	if L == 1 {
		qLatent := a.EmbedQ.Forward(qNope)
		keys := tileHeads(kLatent, h)
		out = nn.ScaledDotProductAttention(b, qLatent, scale, nn.WithKV(keys, keys, kLens), nn.WithMask(mask))
		out = a.Unembed.Forward(out)
	} else {
		keys := projectHeads(kLatent, a.EmbedQ.Weight)
		values := a.Unembed.Forward(kLatent)
		out = nn.ScaledDotProductAttention(b, qNope, scale, nn.WithKV(keys, values, kLens), nn.WithMask(mask))
	}

	gate := mlx.Sigmoid(a.GProj.Forward(x))
	gate = mlx.Transpose(mlx.ExpandDims(gate, -1), 0, 2, 1, 3)
	out = mlx.Mul(out, gate.AsType(out.DType()))
	out = mlx.Transpose(out, 0, 2, 1, 3)
	out = out.Reshape(int(B), int(L), int(h*vDim))
	return a.Dense.Forward(out)
}

func tileHeads(x *mlx.Array, heads int32) *mlx.Array {
	if int32(x.Dim(1)) == heads {
		return x
	}
	b := int32(x.Dim(0))
	t := int32(x.Dim(2))
	d := int32(x.Dim(3))
	x = x.Reshape(int(b), 1, 1, int(t), int(d))
	x = mlx.Tile(x, []int32{1, heads, 1, 1, 1})
	return x.Reshape(int(b), int(heads), int(t), int(d))
}

// projectHeads applies a per-head weight [H, in, out] with no transpose.
// x is [B, 1, T, in].
func projectHeads(x, w *mlx.Array) *mlx.Array {
	return mlx.Matmul(x, mlx.ExpandDims(w, 0))
}

func (m *clampedMLP) Forward(x *mlx.Array) *mlx.Array {
	gate := m.Gate.Forward(x)
	up := m.Up.Forward(x)
	var hidden *mlx.Array
	if m.Limit == 0 {
		hidden = mlx.SwiGLU(gate, up)
	} else {
		hidden = clampedSwiGLU(gate, up, m.Limit)
	}
	return m.Down.Forward(hidden)
}

func clampedSwiGLU(gate, up *mlx.Array, limit float32) *mlx.Array {
	lim := mlx.FromValue(limit).AsType(gate.DType())
	return mlx.Mul(mlx.Minimum(mlx.SiLU(gate), lim), mlx.Clip(up, mlx.Neg(lim), lim))
}

func (m *sparseMoE) Forward(x *mlx.Array) *mlx.Array {
	f32 := mlx.DTypeFloat32
	scores := mlx.Sigmoid(m.Gate.Forward(x.AsType(f32)))
	routing := scores
	if m.ExpertBias != nil {
		routing = mlx.Add(scores, m.ExpertBias.AsType(f32))
	}
	perGroup := int(m.NumExperts / m.NGroup)
	topInGroup := 2
	if perGroup < topInGroup {
		topInGroup = perGroup
	}
	routingG := routing.Reshape(routing.Dim(0), routing.Dim(1), int(m.NGroup), perGroup)
	topIdx := sliceAxis(mlx.Argpartition(mlx.Neg(routingG), topInGroup-1, -1), -1, 0, topInGroup)
	groupScores := mlx.Sum(mlx.TakeAlongAxis(routingG, topIdx, -1), -1, true)
	maskGroups := int(m.NGroup - m.TopkGroup)
	if maskGroups > 0 {
		groupIdx := sliceAxis(mlx.Argpartition(groupScores, maskGroups-1, -2), -2, 0, maskGroups)
		// put_along_axis requires every axis but the indexed one to match.
		// Group scores are kept as [..., 1], so repeat that index across the group.
		if groupIdx.Dim(groupIdx.NumDims()-1) != routingG.Dim(routingG.NumDims()-1) {
			reps := make([]int32, groupIdx.NumDims())
			for i := range reps {
				reps[i] = 1
			}
			reps[len(reps)-1] = int32(routingG.Dim(routingG.NumDims() - 1))
			groupIdx = mlx.Tile(groupIdx, reps)
		}
		negInf := constLike(groupIdx.Dims(), float32(math.Inf(-1))).AsType(routingG.DType())
		routingG = routingG.PutAlongAxis(groupIdx, negInf, -2)
	}
	routing = routingG.Reshape(routing.Dim(0), routing.Dim(1), int(m.NumExperts))
	scores = scores.Reshape(scores.Dim(0), scores.Dim(1), int(m.NumExperts))

	inds := sliceAxis(mlx.Argpartition(mlx.Neg(routing), int(m.TopK)-1, -1), -1, 0, int(m.TopK))
	chosen := mlx.TakeAlongAxis(scores, inds, -1)
	denom := mlx.AddScalar(mlx.Sum(chosen, -1, true), 1e-20)
	weights := mlx.MulScalar(mlx.Div(chosen, denom), m.Scale)

	down := gatherExperts(x, m.GateE, m.UpE, m.DownE, inds, m.Hidden, m.Limit)
	mixed := mlx.Sum(mlx.Mul(down, mlx.ExpandDims(weights.AsType(down.DType()), -1)), 2, false)
	if m.Shared != nil {
		mixed = mlx.Add(mixed, m.Shared.Forward(x))
	}
	return mixed
}

func gatherExperts(x *mlx.Array, gate, up, down nn.LinearLayer, indices *mlx.Array, hidden int32, limit float32) *mlx.Array {
	dims := x.Dims()
	B, L := int32(dims[0]), int32(dims[1])
	topK := int32(indices.Dim(2))
	xFlat := mlx.Reshape(mlx.ExpandDims(mlx.ExpandDims(x, -2), -2), B*L, 1, 1, hidden)
	idxFlat := mlx.Reshape(indices, B*L, topK)

	doSort := B*L >= 64
	var invOrder *mlx.Array
	n := B * L * topK
	if doSort {
		idxAll := mlx.Flatten(idxFlat)
		order := mlx.Argsort(idxAll, 0)
		invOrder = mlx.Argsort(order, 0)
		xFlat = mlx.ExpandDims(mlx.Take(mlx.Squeeze(xFlat, 1), mlx.FloorDivideScalar(order, topK), 0), 1)
		idxFlat = mlx.Reshape(mlx.Take(idxAll, order, 0), n, 1)
	}

	gateOut := gatherLinear(xFlat, gate, idxFlat, doSort)
	upOut := gatherLinear(xFlat, up, idxFlat, doSort)
	var hiddenOut *mlx.Array
	if limit == 0 {
		hiddenOut = mlx.SwiGLU(gateOut, upOut)
	} else {
		hiddenOut = clampedSwiGLU(gateOut, upOut, limit)
	}
	y := gatherLinear(hiddenOut, down, idxFlat, doSort)
	if doSort {
		y = mlx.Reshape(mlx.Take(mlx.Squeeze(mlx.Squeeze(y, 2), 1), invOrder, 0), B*L, topK, hidden)
	} else {
		y = mlx.Squeeze(y, 2)
	}
	return mlx.Reshape(y, B, L, topK, hidden)
}

func gatherLinear(x *mlx.Array, layer nn.LinearLayer, idx *mlx.Array, sorted bool) *mlx.Array {
	switch w := layer.(type) {
	case *nn.QuantizedLinear:
		return mlx.GatherQMM(x, w.Weight, w.Scales, w.QBiases, nil, idx, true, w.GroupSize, w.Bits, w.Mode, sorted)
	case *nn.Linear:
		return mlx.GatherMM(x, mlx.Transpose(w.Weight, 0, 2, 1), nil, idx, sorted)
	default:
		panic("bailing expert projection is not a linear")
	}
}
