package raon1

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

// rda is the linear attention layer: a SiLU depthwise conv on qkv, an L2
// gate, and a per-dimension gated delta. The recurrence stays in float32.
type rda struct {
	Q, K, V, G, FA, FB, B, W, O nn.LinearLayer
	Conv                        *mlx.Array
	AExp, Dt                    *mlx.Array
	ONorm                       *nn.RMSNorm
	Lower                       *float32
	Heads, Dim, Kernel          int
	InvSqrt                     float32
}

func loadRDA(tensors map[string]*mlx.Array, linears modelFactory, path string, cfg *Config) (*rda, error) {
	heads, dim := cfg.RDA.NumHeads, cfg.RDA.HeadDim
	proj := heads * dim
	make := func(name string) (nn.LinearLayer, error) {
		return makeScaled(linears, tensors, path+"."+name)
	}
	q, err := make("q_proj")
	if err != nil {
		return nil, err
	}
	k, err := make("k_proj")
	if err != nil {
		return nil, err
	}
	v, err := make("v_proj")
	if err != nil {
		return nil, err
	}
	g, err := make("g_proj")
	if err != nil {
		return nil, err
	}
	o, err := make("o_proj")
	if err != nil {
		return nil, err
	}
	fa, err := make("f_a_proj")
	if err != nil {
		return nil, err
	}
	fb, err := make("f_b_proj")
	if err != nil {
		return nil, err
	}
	b, err := make("b_proj")
	if err != nil {
		return nil, err
	}
	w, err := make("rda_w_proj")
	if err != nil {
		return nil, err
	}
	if q.OutputDim() != int32(proj) || fb.OutputDim() != int32(proj) || b.OutputDim() != int32(heads) || w.OutputDim() != int32(heads) {
		return nil, fmt.Errorf("%s projection width does not match %d heads", path, heads)
	}
	conv := asConv(tensors[path+".qkv_conv1d.weight"])
	alog := tensors[path+".A_log"]
	dt := tensors[path+".dt_bias"]
	normW := tensors[path+".o_norm.weight"]
	if conv == nil || alog == nil || dt == nil || normW == nil {
		return nil, fmt.Errorf("%s is missing conv, A_log, dt_bias, or o_norm", path)
	}
	if conv.NumDims() != 3 || conv.Dim(0) != 3*proj || conv.Dim(1) != cfg.RDA.ConvKernel || conv.Dim(2) != 1 {
		return nil, fmt.Errorf("%s qkv conv shape %v", path, conv.Dims())
	}
	if alog.Size() != heads || dt.Size() != proj || normW.Size() != dim {
		return nil, fmt.Errorf("%s recurrent parameter shape", path)
	}
	f32 := mlx.DTypeFloat32
	a := &rda{
		Q: q, K: k, V: v, G: g, FA: fa, FB: fb, B: b, W: w, O: o,
		Conv:    conv,
		AExp:    mlx.Exp(alog.AsType(f32)).Reshape(heads, 1),
		Dt:      dt.AsType(f32).Reshape(heads, dim),
		ONorm:   nn.NewRMSNorm(normW, cfg.RMSNormEps),
		Heads:   heads,
		Dim:     dim,
		Kernel:  cfg.RDA.ConvKernel,
		InvSqrt: float32(1 / math.Sqrt(float64(dim))),
	}
	if cfg.RDA.GateLowerBound != nil {
		bound := *cfg.RDA.GateLowerBound
		a.Lower = &bound
	}
	return a, nil
}

func (a *rda) Forward(x *mlx.Array, b *batch.Batch, c cache.Cache) *mlx.Array {
	rc, ok := c.(*cache.RecurrentCache)
	if !ok || rc == nil {
		panic("raon1 RDA layer requires a recurrent cache")
	}
	L := x.Dim(1)
	if mask := queryMask(b, L); mask != nil {
		x = mlx.Where(mlx.ExpandDims(mask, -1), x, mlx.FromValue(float32(0)).AsType(x.DType()))
	}
	hist := rc.Get(b, x.DType())
	fwd := L
	if b != nil && len(b.SeqQueryLens) > 0 && int(b.SeqQueryLens[0]) > 0 {
		fwd = int(b.SeqQueryLens[0])
	}
	splits := rc.SnapshotSplits(fwd)

	q := a.Q.Forward(denseInput(a.Q, x))
	k := a.K.Forward(denseInput(a.K, x))
	v := a.V.Forward(denseInput(a.V, x))
	graw := a.G.Forward(denseInput(a.G, x))
	fa := a.FA.Forward(denseInput(a.FA, x))
	braw := a.B.Forward(denseInput(a.B, x))
	delta := a.W.Forward(denseInput(a.W, x))

	convOut, convStates := a.conv(mlx.Concatenate([]*mlx.Array{q, k, v}, -1), hist.ConvState(), splits)
	proj := a.Heads * a.Dim
	B := x.Dim(0)
	f32 := mlx.DTypeFloat32
	q = sliceAxis(convOut, -1, 0, proj).Reshape(B, L, a.Heads, a.Dim).AsType(f32)
	k = sliceAxis(convOut, -1, proj, 2*proj).Reshape(B, L, a.Heads, a.Dim).AsType(f32)
	v = sliceAxis(convOut, -1, 2*proj, 3*proj).Reshape(B, L, a.Heads, a.Dim).AsType(f32)
	q = mlx.MulScalar(l2norm(q), a.InvSqrt)
	k = l2norm(k)

	decay := a.FB.Forward(denseInput(a.FB, fa)).Reshape(B, L, a.Heads, a.Dim)
	v, g, beta := a.gates(braw, delta, v, decay)
	y, dStates := scanGatedDelta(q, k, v, g, beta, hist.DeltaState(), queryMask(b, L), splits)
	rc.Put(b, convStates, dStates)

	y = mlx.RMSNormFn(y, a.ONorm.Weight.AsType(f32), a.ONorm.Eps)
	gate := mlx.Sigmoid(graw.Reshape(B, L, a.Heads, a.Dim).AsType(f32))
	y = mlx.Mul(y, gate).AsType(x.DType())
	return a.O.Forward(denseInput(a.O, y.Reshape(B, L, proj)))
}

func (a *rda) conv(x, state *mlx.Array, splits []int) (*mlx.Array, []*mlx.Array) {
	f32 := mlx.DTypeFloat32
	tail := a.Kernel - 1
	signal := x
	if tail > 0 {
		signal = mlx.Concatenate([]*mlx.Array{state, x}, 1)
	}
	y := mlx.SiLU(mlx.DepthwiseConv1d(signal.AsType(f32), a.Conv.AsType(f32), nil)).AsType(x.DType())
	ends := append(append([]int{}, splits...), x.Dim(1))
	states := make([]*mlx.Array, len(ends))
	for i, end := range ends {
		if tail == 0 {
			states[i] = mlx.Zeros(x.DType(), x.Dim(0), 0, x.Dim(2))
			continue
		}
		states[i] = sliceAxis(signal, 1, end, end+tail)
	}
	return y, states
}

func (a *rda) gates(braw, delta, v, decay *mlx.Array) (*mlx.Array, *mlx.Array, *mlx.Array) {
	f32 := mlx.DTypeFloat32
	braw = braw.AsType(f32)
	delta = delta.AsType(f32)
	negB := mlx.Neg(braw)
	ratio := mlx.Exp(mlx.Add(
		mlx.Neg(mlx.Softplus(mlx.Neg(mlx.Add(braw, delta)))),
		mlx.Softplus(negB),
	))
	v = mlx.Mul(v.AsType(f32), mlx.ExpandDims(ratio, -1))
	dec := mlx.Mul(mlx.Add(decay.AsType(f32), a.Dt), a.AExp)
	var logDec *mlx.Array
	if a.Lower != nil {
		logDec = mlx.MulScalar(mlx.Sigmoid(dec), *a.Lower)
	} else {
		logDec = mlx.Neg(mlx.Softplus(dec))
	}
	return v, mlx.Exp(logDec), mlx.Sigmoid(braw)
}
