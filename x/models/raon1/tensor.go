package raon1

import (
	"github.com/ollama/ollama/x/mlxrunner/batch"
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

func denseInput(layer nn.LinearLayer, x *mlx.Array) *mlx.Array {
	w, ok := layer.(*nn.Linear)
	if !ok || w == nil || w.Weight == nil || w.Weight.DType() == x.DType() {
		return x
	}
	return x.AsType(w.Weight.DType())
}

func asConv(w *mlx.Array) *mlx.Array {
	if w != nil && w.NumDims() == 3 && w.Dim(1) == 1 && w.Dim(2) > 1 {
		return mlx.Transpose(w, 0, 2, 1)
	}
	return w
}

func l2norm(x *mlx.Array) *mlx.Array {
	n := mlx.Sum(mlx.Mul(x, x), -1, true).Sqrt()
	return mlx.Div(x, mlx.Maximum(n, mlx.FromValue(float32(1e-6))))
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

func queryMask(b *batch.Batch, L int) *mlx.Array {
	if b == nil || len(b.SeqQueryLens) == 0 {
		return nil
	}
	full := true
	for _, n := range b.SeqQueryLens {
		if int(n) < L {
			full = false
			break
		}
	}
	if full {
		return nil
	}
	rows := len(b.SeqQueryLens)
	vals := make([]bool, rows*L)
	for i, n := range b.SeqQueryLens {
		if int(n) > L {
			n = int32(L)
		}
		for j := int32(0); j < n; j++ {
			vals[i*L+int(j)] = true
		}
	}
	return mlx.FromValues(vals, rows, L)
}

func keyLens(b *batch.Batch, rows, L int) []int32 {
	out := make([]int32, rows)
	for i := range out {
		ql := int32(L)
		off := int32(0)
		if b != nil {
			if i < len(b.SeqQueryLens) && b.SeqQueryLens[i] > 0 {
				ql = b.SeqQueryLens[i]
			}
			if i < len(b.SeqOffsets) {
				off = b.SeqOffsets[i]
			}
		}
		out[i] = off + ql
	}
	return out
}

func tileHeads(x *mlx.Array, heads int) *mlx.Array {
	if x.Dim(1) == heads {
		return x
	}
	b, t, d := x.Dim(0), x.Dim(2), x.Dim(3)
	x = mlx.Tile(x.Reshape(b, 1, 1, t, d), []int32{1, int32(heads), 1, 1, 1})
	return x.Reshape(b, heads, t, d)
}

func projectHeads(x, w *mlx.Array) *mlx.Array {
	return mlx.Matmul(x, mlx.ExpandDims(w, 0))
}
