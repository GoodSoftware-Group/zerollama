package bailing_moe_v3

import (
	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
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

func sliceLast(x *mlx.Array, start, stop int32) *mlx.Array {
	return sliceAxis(x, -1, int(start), int(stop))
}

// sanitizeConvWeight turns an MLX conv kernel into [C, K].
// Depthwise exports are [C, 1, K] or, after a moveaxis, [C, K, 1].
func sanitizeConvWeight(w *mlx.Array) *mlx.Array {
	if w == nil || w.NumDims() != 3 {
		return w
	}
	if w.Dim(1) == 1 {
		return mlx.Reshape(w, int32(w.Dim(0)), int32(w.Dim(2)))
	}
	if w.Dim(2) == 1 {
		return mlx.Reshape(w, int32(w.Dim(0)), int32(w.Dim(1)))
	}
	return w
}

func queryMask(b *batch.Batch, L int32) *mlx.Array {
	if b == nil || len(b.SeqQueryLens) == 0 {
		return nil
	}
	full := true
	for _, n := range b.SeqQueryLens {
		if n < L {
			full = false
			break
		}
	}
	if full {
		return nil
	}
	rows := len(b.SeqQueryLens)
	vals := make([]bool, rows*int(L))
	for i, n := range b.SeqQueryLens {
		if n > L {
			n = L
		}
		for j := int32(0); j < n; j++ {
			vals[i*int(L)+int(j)] = true
		}
	}
	return mlx.FromValues(vals, rows, int(L))
}

func seqOffsets(b *batch.Batch, rows int) []int32 {
	if b != nil && len(b.SeqOffsets) == rows {
		return b.SeqOffsets
	}
	return make([]int32, rows)
}

func keyLens(b *batch.Batch, rows int, L int32, offsets []int32) []int32 {
	out := make([]int32, rows)
	for i := range out {
		ql := L
		if b != nil && i < len(b.SeqQueryLens) && b.SeqQueryLens[i] > 0 {
			ql = b.SeqQueryLens[i]
		}
		off := int32(0)
		if i < len(offsets) {
			off = offsets[i]
		}
		out[i] = off + ql
	}
	return out
}

func constLike(shape []int, v float32) *mlx.Array {
	return mlx.AddScalar(mlx.Zeros(mlx.DTypeFloat32, shape...), v)
}
