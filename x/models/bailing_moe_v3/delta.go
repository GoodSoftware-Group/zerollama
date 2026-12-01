package bailing_moe_v3

import (
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// scanGatedDelta runs the KDA recurrence with a per-dimension decay.
// g is [B, T, H, Dk]. The shared FastGatedDelta kernel only accepts a
// per-head decay [B, T, H], which is a different recurrence.
//
// states holds the float32 state at each interior split and at the end,
// matching RecurrentCache.Put. out is [B, T, H, Dv] in float32.
func scanGatedDelta(q, k, v, g, beta, state, mask *mlx.Array, splits []int) (out *mlx.Array, states []*mlx.Array) {
	if mask != nil {
		b := int32(mask.Dim(0))
		t := int32(mask.Dim(1))
		m4 := mlx.Reshape(mask, b, t, 1, 1)
		m3 := mlx.Reshape(mask, b, t, 1)
		zero := mlx.FromValue(float32(0))
		one := mlx.FromValue(float32(1))
		q = mlx.Where(m4, q, zero)
		k = mlx.Where(m4, k, zero)
		v = mlx.Where(m4, v, zero)
		beta = mlx.Where(m3, beta, zero)
		g = mlx.Where(m4, g, one)
	}

	tLen := q.Dim(1)
	b := int32(q.Dim(0))
	h := int32(q.Dim(2))
	dk := int32(q.Dim(3))
	dv := int32(v.Dim(3))

	want := map[int]struct{}{}
	for _, s := range splits {
		want[s] = struct{}{}
	}
	ys := make([]*mlx.Array, 0, tLen)
	for t := 0; t < tLen; t++ {
		ti := int32(t)
		qt := mlx.Squeeze(mlx.SliceStartStop(q, []int32{0, ti, 0, 0}, []int32{b, ti + 1, h, dk}), 1)
		kt := mlx.Squeeze(mlx.SliceStartStop(k, []int32{0, ti, 0, 0}, []int32{b, ti + 1, h, dk}), 1)
		vt := mlx.Squeeze(mlx.SliceStartStop(v, []int32{0, ti, 0, 0}, []int32{b, ti + 1, h, dv}), 1)
		gt := mlx.Squeeze(mlx.SliceStartStop(g, []int32{0, ti, 0, 0}, []int32{b, ti + 1, h, dk}), 1)
		bt := mlx.Squeeze(mlx.SliceStartStop(beta, []int32{0, ti, 0}, []int32{b, ti + 1, h}), 1)
		var y *mlx.Array
		y, state = deltaStep(qt, kt, vt, gt, bt, state)
		ys = append(ys, mlx.ExpandDims(y, 1))
		if _, ok := want[t+1]; ok {
			states = append(states, state)
		}
	}
	states = append(states, state)
	if len(ys) == 1 {
		return ys[0], states
	}
	return mlx.Concatenate(ys, 1), states
}

// deltaStep is one token of gated delta with g shaped [B, H, Dk].
// state is [B, H, Dv, Dk].
func deltaStep(q, k, v, g, beta, state *mlx.Array) (y, next *mlx.Array) {
	gE := mlx.ExpandDims(g, -2)
	kE := mlx.ExpandDims(k, -2)
	next = mlx.Mul(state, gE)
	kvMem := mlx.Sum(mlx.Mul(next, kE), -1, false)
	delta := mlx.Mul(mlx.Sub(v, kvMem), mlx.ExpandDims(beta, -1))
	next = mlx.Add(next, mlx.Mul(kE, mlx.ExpandDims(delta, -1)))
	y = mlx.Sum(mlx.Mul(next, mlx.ExpandDims(q, -2)), -1, false)
	return y, next
}
