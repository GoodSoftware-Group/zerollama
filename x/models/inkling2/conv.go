package inkling2

import (
	"math"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

// shortConv is a depthwise causal conv of width K with a residual skip,
// scaled by 1/sqrt(K+1). Slot selects the tail in the visit cache.
type shortConv struct {
	Weight *mlx.Array
	Kernel int
	Slot   int
}

func (s *shortConv) apply(x, residual *mlx.Array, cache *visitCache, outDtype mlx.DType) *mlx.Array {
	f32 := mlx.DTypeFloat32
	xf := x.AsType(f32)
	b, c := xf.Dim(0), xf.Dim(2)
	tail := s.Kernel - 1
	state := cache.get(s.Slot)
	if state == nil || state.Dim(0) != b || state.Dim(2) != c || state.Dim(1) != tail {
		state = mlx.Zeros(f32, b, tail, c)
	} else {
		state = state.AsType(f32)
	}
	ctx := mlx.Concatenate([]*mlx.Array{state, xf}, 1)
	cache.put(s.Slot, sliceAxis(ctx, 1, ctx.Dim(1)-tail, ctx.Dim(1)))
	y := mlx.DepthwiseConv1d(ctx, s.Weight.AsType(f32), nil)
	y = mlx.DivScalar(mlx.Add(y, xf), float32(math.Sqrt(float64(s.Kernel+1))))
	if residual != nil {
		y = mlx.Add(y, residual.AsType(f32))
	}
	return y.AsType(outDtype)
}

// dynamicConv adds an input-dependent tap to a static depthwise kernel.
// The residual scale is 1/sqrt(2K+1).
type dynamicConv struct {
	Static *mlx.Array
	Proj   nn.LinearLayer
	Kernel int
	Heads  int
	Slot   int
}

func (d *dynamicConv) apply(x, dynamic, residual *mlx.Array, cache *visitCache, outDtype mlx.DType) *mlx.Array {
	f32 := mlx.DTypeFloat32
	xf := x.AsType(f32)
	b, length, channels := xf.Dim(0), xf.Dim(1), xf.Dim(2)
	tail := d.Kernel - 1
	state := cache.get(d.Slot)
	if state == nil || state.Dim(0) != b || state.Dim(2) != channels || state.Dim(1) != tail {
		state = mlx.Zeros(f32, b, tail, channels)
	} else {
		state = state.AsType(f32)
	}
	ctx := mlx.Concatenate([]*mlx.Array{state, xf}, 1)
	cache.put(d.Slot, sliceAxis(ctx, 1, ctx.Dim(1)-tail, ctx.Dim(1)))

	headDim := channels / d.Heads
	dyn := d.Proj.Forward(dynamic).AsType(f32).Reshape(b, length, d.Heads, 1, d.Kernel)
	st := mlx.Transpose(d.Static.AsType(f32), 1, 0).Reshape(1, 1, d.Heads, headDim, d.Kernel)
	weights := mlx.Add(st, dyn)
	acc := mlx.Zeros(f32, b, length, d.Heads, headDim)
	for lag := 0; lag < d.Kernel; lag++ {
		start := d.Kernel - 1 - lag
		vals := sliceAxis(ctx, 1, start, start+length).Reshape(b, length, d.Heads, headDim)
		w := sliceAxis(weights, 4, lag, lag+1).Squeeze(4)
		acc = mlx.Add(acc, mlx.Mul(vals, w))
	}
	y := mlx.DivScalar(mlx.Add(acc.Reshape(b, length, channels), xf), float32(math.Sqrt(float64(2*d.Kernel+1))))
	if residual != nil {
		y = mlx.Add(y, residual.AsType(f32))
	}
	return y.AsType(outDtype)
}
