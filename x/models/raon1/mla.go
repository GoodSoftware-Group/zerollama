package raon1

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

// mla is low-rank attention. The extra half is a plain dot product: this
// checkpoint's rope_parameters is null, so there is no rotary op. The extra
// scores are already multiplied by the attention scale and added as the mask,
// which is how the reference SDPA consumes them.
type mla struct {
	QA, QB, KVA, G, O  nn.LinearLayer
	QANorm, KVNorm     *nn.RMSNorm
	EmbedQ, Unembed    *nn.MultiLinear
	Heads              int
	Nope, Extra, KV, V int
	Scale              float32
}

func loadMLA(tensors map[string]*mlx.Array, linears modelFactory, path string, cfg *Config) (*mla, error) {
	make := func(name string) (nn.LinearLayer, error) {
		return makeScaled(linears, tensors, path+"."+name)
	}
	qa, err := make("q_a_proj")
	if err != nil {
		return nil, err
	}
	qb, err := make("q_b_proj")
	if err != nil {
		return nil, err
	}
	kva, err := make("kv_a_proj_with_mqa")
	if err != nil {
		return nil, err
	}
	o, err := make("o_proj")
	if err != nil {
		return nil, err
	}
	var g nn.LinearLayer
	if cfg.outputGate() {
		g, err = make("g_proj")
		if err != nil {
			return nil, err
		}
	}
	qaW := tensors[path+".q_a_layernorm.weight"]
	kvW := tensors[path+".kv_a_layernorm.weight"]
	kvb := tensors[path+".kv_b_proj.weight"]
	if qaW == nil || kvW == nil || kvb == nil {
		return nil, fmt.Errorf("%s is missing a norm or kv_b_proj", path)
	}
	if tensors[path+".kv_b_proj.scales"] != nil {
		return nil, fmt.Errorf("%s quantized kv_b_proj is not applied", path)
	}
	embedW, unembedW, err := splitKVB(kvb, cfg.NumAttentionHeads, cfg.QKNopeHeadDim, cfg.VHeadDim)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &mla{
		QA: qa, QB: qb, KVA: kva, G: g, O: o,
		QANorm:  nn.NewRMSNorm(qaW, cfg.MLALatentNormEps),
		KVNorm:  nn.NewRMSNorm(kvW, cfg.MLALatentNormEps),
		EmbedQ:  nn.NewMultiLinear(embedW),
		Unembed: nn.NewMultiLinear(unembedW),
		Heads:   cfg.NumAttentionHeads,
		Nope:    cfg.QKNopeHeadDim,
		Extra:   cfg.QKRopeHeadDim,
		KV:      cfg.KVLoraRank,
		V:       cfg.VHeadDim,
		Scale:   float32(1 / math.Sqrt(float64(cfg.QKNopeHeadDim+cfg.QKRopeHeadDim))),
	}, nil
}

func splitKVB(w *mlx.Array, heads, nope, vDim int) (embed, unembed *mlx.Array, err error) {
	if w == nil || w.NumDims() != 2 {
		return nil, nil, fmt.Errorf("kv_b_proj weight must be 2D")
	}
	kv := w.Dim(1)
	want := heads * (nope + vDim)
	if w.Dim(0) != want {
		return nil, nil, fmt.Errorf("kv_b_proj rows %d, want %d", w.Dim(0), want)
	}
	shaped := w.Reshape(heads, nope+vDim, kv)
	embed = mlx.Transpose(sliceAxis(shaped, 1, 0, nope), 0, 2, 1)
	unembed = sliceAxis(shaped, 1, nope, nope+vDim)
	return embed, unembed, nil
}

func (a *mla) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache) *mlx.Array {
	kc, ok := c.(*cache.KVCache)
	if !ok || kc == nil {
		panic("raon1 MLA layer requires a KV cache")
	}
	B, L := x.Dim(0), x.Dim(1)
	qa := a.QA.Forward(denseInput(a.QA, x))
	q := a.QB.Forward(denseInput(a.QB, a.QANorm.Forward(qa, 0)))
	q = mlx.Transpose(q.Reshape(B, L, a.Heads, a.Nope+a.Extra), 0, 2, 1, 3)
	qNope := sliceAxis(q, -1, 0, a.Nope)
	qExtra := sliceAxis(q, -1, a.Nope, a.Nope+a.Extra)

	kva := a.KVA.Forward(denseInput(a.KVA, x))
	latent := a.KVNorm.Forward(sliceAxis(kva, -1, 0, a.KV), 0)
	extra := sliceAxis(kva, -1, a.KV, a.KV+a.Extra)
	hist := kc.Update(b, mlx.ExpandDims(latent, 1), mlx.ExpandDims(extra, 1))

	pe := mlx.Matmul(mlx.MulScalar(qExtra, a.Scale), mlx.Transpose(hist.V(), 0, 1, 3, 2))
	mask := nn.CausalMask().Intersect(nn.ArrayMask(pe))
	kLens := keyLens(b, B, L)

	var out *mlx.Array
	if L == 1 {
		keys := tileHeads(hist.K(), a.Heads)
		out = nn.ScaledDotProductAttention(b, a.EmbedQ.Forward(qNope), a.Scale, nn.WithKV(keys, keys, kLens), nn.WithMask(mask))
		out = a.Unembed.Forward(out)
	} else {
		keys := projectHeads(hist.K(), a.EmbedQ.Weight)
		values := a.Unembed.Forward(hist.K())
		out = nn.ScaledDotProductAttention(b, qNope, a.Scale, nn.WithKV(keys, values, kLens), nn.WithMask(mask))
	}
	out = mlx.Transpose(out, 0, 2, 1, 3).Reshape(B, L, a.Heads*a.V)
	if a.G != nil {
		out = mlx.Mul(out, mlx.Sigmoid(a.G.Forward(denseInput(a.G, x))).AsType(out.DType()))
	}
	return a.O.Forward(denseInput(a.O, out))
}
