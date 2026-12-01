package inkling2

import (
	"math"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

func sliceAxis(x *mlx.Array, axis, start, stop int) *mlx.Array {
	if axis < 0 {
		axis += x.NumDims()
	}
	st := make([]int32, x.NumDims())
	en := make([]int32, x.NumDims())
	for i := 0; i < x.NumDims(); i++ {
		en[i] = int32(x.Dim(i))
	}
	st[axis] = int32(start)
	en[axis] = int32(stop)
	return mlx.SliceStartStop(x, st, en)
}

func takeState(x *mlx.Array, i int) *mlx.Array {
	n := x.Dim(2)
	if i >= n {
		i = n - 1
	}
	if i < 0 {
		i = 0
	}
	return sliceAxis(x, 2, i, i+1).Squeeze(2)
}

func asDepthwise(w *mlx.Array) *mlx.Array {
	if w == nil || w.NumDims() != 3 {
		return w
	}
	// [C, 1, K] -> [C, K, 1]. The pack already stores [C, K, 1].
	if w.Dim(1) == 1 && w.Dim(2) != 1 {
		return mlx.Transpose(w, 0, 2, 1)
	}
	return w
}

func linearDtype(l nn.LinearLayer) mlx.DType {
	switch w := l.(type) {
	case *nn.Linear:
		if w != nil && w.Weight != nil {
			return w.Weight.DType()
		}
	case *nn.QuantizedLinear:
		if w != nil && w.Scales != nil {
			return w.Scales.DType()
		}
	}
	return mlx.DTypeFloat32
}

func applyNorm(n *nn.RMSNorm, x *mlx.Array, eps float32) *mlx.Array {
	if n == nil || n.Weight == nil {
		return mlx.RMSNormFn(x, nil, eps)
	}
	return n.Forward(x.AsType(n.Weight.DType()), eps)
}

func l2Clip(x *mlx.Array, threshold float32, scale *mlx.Array) *mlx.Array {
	dtype := x.DType()
	xf := x.AsType(mlx.DTypeFloat32)
	if scale != nil {
		s := scale.AsType(mlx.DTypeFloat32)
		for s.NumDims() < xf.NumDims() {
			s = mlx.ExpandDims(s, 0)
		}
		xf = mlx.Mul(xf, s)
	}
	norm := mlx.Sum(mlx.Mul(xf, xf), -1, true).Sqrt()
	factor := mlx.Minimum(
		mlx.Div(mlx.FromValue(threshold), mlx.AddScalar(norm, 1e-6)),
		mlx.FromValue(float32(1)),
	)
	return mlx.Mul(xf, factor).AsType(dtype)
}

func applyLogTau(q, r *mlx.Array, offset int, alpha float32, floor int) (*mlx.Array, *mlx.Array) {
	length := q.Dim(1)
	f32 := mlx.DTypeFloat32
	pos := mlx.AddScalar(mlx.Arange(0, float64(length), 1, f32), float32(offset+1))
	ratio := mlx.Maximum(mlx.Div(pos, mlx.FromValue(float32(floor))), mlx.FromValue(float32(1)))
	tau := mlx.Reshape(mlx.AddScalar(mlx.MulScalar(mlx.Log(ratio), alpha), 1), 1, int32(length), 1, 1)
	return mlx.Mul(q.AsType(f32), tau).AsType(q.DType()), mlx.Mul(r.AsType(f32), tau).AsType(r.DType())
}

// bandedMask gathers the relative-position table onto keys.
// rel is [B, LQ, H, d], proj is [d, extent], and the result is [B, H, LQ, S].
// Negative distances and, on sliding layers, distances at or past the window
// are additive -1e30. Distances past the table contribute 0.
func bandedMask(rel, proj *mlx.Array, qOffset, nKeys, sliding, extent int, dtype mlx.DType) *mlx.Array {
	f32 := mlx.DTypeFloat32
	b, lq, h := rel.Dim(0), rel.Dim(1), rel.Dim(2)
	rl := mlx.Transpose(mlx.Matmul(rel.AsType(f32), proj.AsType(f32)), 0, 2, 1, 3)
	qp := mlx.AddScalar(mlx.Arange(0, float64(lq), 1, f32), float32(qOffset))
	kp := mlx.Arange(0, float64(nKeys), 1, f32)
	dist := mlx.Sub(mlx.ExpandDims(qp, 1), mlx.ExpandDims(kp, 0))
	dist = mlx.Reshape(dist, 1, 1, int32(lq), int32(nKeys))
	idx := mlx.Clip(dist, mlx.FromValue(float32(0)), mlx.FromValue(float32(extent-1))).AsType(mlx.DTypeInt32)
	idx = mlx.BroadcastTo(idx, int32(b), int32(h), int32(lq), int32(nKeys))
	pb := mlx.TakeAlongAxis(rl, idx, -1)
	zero := mlx.FromValue(float32(0))
	beyond := dist.Greater(mlx.FromValue(float32(extent - 1)))
	pb = mlx.Where(beyond, zero, pb)
	masked := dist.Less(zero)
	if sliding > 0 {
		far := dist.Greater(mlx.FromValue(float32(sliding - 1)))
		masked = mlx.Where(far, far, masked)
	}
	neg := mlx.FromValue(float32(-1e30))
	return mlx.Where(masked, neg, pb).AsType(dtype)
}

func stackF32(items []*mlx.Array) *mlx.Array {
	f32 := mlx.DTypeFloat32
	cast := make([]*mlx.Array, len(items))
	for i, item := range items {
		cast[i] = item.AsType(f32)
	}
	if len(cast) == 1 {
		return mlx.ExpandDims(cast[0], 2)
	}
	return mlx.Stack(cast, 2)
}

func rmsStack(items []*mlx.Array, eps float32) *mlx.Array {
	return mlx.RMSNormFn(stackF32(items), nil, eps)
}

// mixResidual softmax-mixes earlier block outputs with the current partial.
// query is [H] or [Q, H]. The result is [B, T, Q, H] in float32.
func mixResidual(blocks []*mlx.Array, partial, query *mlx.Array, normalize bool, eps float32) *mlx.Array {
	items := make([]*mlx.Array, 0, len(blocks)+1)
	items = append(items, blocks...)
	items = append(items, partial)
	stacked := stackF32(items)
	keys := mlx.RMSNormFn(stacked, nil, eps)
	q := query.AsType(mlx.DTypeFloat32)
	if q.NumDims() == 1 {
		q = mlx.ExpandDims(q, 0)
	}
	scale := float32(1 / math.Sqrt(float64(stacked.Dim(3))))
	scores := mlx.MulScalar(mlx.Matmul(keys, mlx.Transpose(q, 1, 0)), scale)
	weights := mlx.Transpose(mlx.SoftmaxAxis(scores, -2, true), 0, 1, 3, 2)
	values := keys
	if !normalize {
		values = stacked
	}
	return mlx.Matmul(weights, values)
}

// attendMessages mixes the previous pass into four streams. query is [4, H],
// bank is [B, T, N, H], and the result is [B, T, 4, H].
func attendMessages(query, bank *mlx.Array) *mlx.Array {
	f32 := mlx.DTypeFloat32
	q := query.AsType(f32)
	bnk := bank.AsType(f32)
	scale := float32(1 / math.Sqrt(float64(q.Dim(q.NumDims()-1))))
	qt := mlx.Reshape(q, 1, 1, int32(q.Dim(0)), int32(q.Dim(1)))
	scores := mlx.MulScalar(mlx.Matmul(qt, mlx.Transpose(bnk, 0, 1, 3, 2)), scale)
	return mlx.Matmul(mlx.SoftmaxAxis(scores, -1, true), bnk)
}

func situ(up, gate *mlx.Array, gateCap, upCap float32) *mlx.Array {
	f32 := mlx.DTypeFloat32
	g := gate.AsType(f32)
	u := up.AsType(f32)
	gc := mlx.FromValue(gateCap)
	uc := mlx.FromValue(upCap)
	gs := mlx.Mul(gc, g.Divide(gc).Tanh())
	us := mlx.Mul(uc, u.Divide(uc).Tanh())
	return mlx.Mul(mlx.Mul(gs, mlx.Sigmoid(g)), us).AsType(gate.DType())
}
