package raon1

import (
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/models/nn"
)

// mlp is the dense SiTU block on the first layer and the shared expert.
type mlp struct {
	Gate, Up, Down nn.LinearLayer
	GateCap, UpCap float32
}

func (m *mlp) Forward(x *mlx.Array) *mlx.Array {
	gate := m.Gate.Forward(denseInput(m.Gate, x))
	up := m.Up.Forward(denseInput(m.Up, x))
	return m.Down.Forward(denseInput(m.Down, situ(up, gate, m.GateCap, m.UpCap)))
}

// sparseMoE is a sigmoid top-k router. The bias picks the experts; the
// weights are the unbiased scores, renormalized and scaled.
type sparseMoE struct {
	Gate              nn.LinearLayer
	Bias              *mlx.Array
	GateE, UpE, DownE nn.LinearLayer
	Shared            *mlp
	Steer             *mlx.Array
	Alpha             float32
	TopK              int
	Scale             float32
	Hidden            int
	GateCap, UpCap    float32
	Renorm            bool
}

func (m *sparseMoE) Forward(x *mlx.Array) *mlx.Array {
	f32 := mlx.DTypeFloat32
	scores := mlx.Sigmoid(m.Gate.Forward(denseInput(m.Gate, x)).AsType(f32))
	routing := scores
	if m.Bias != nil {
		routing = mlx.Add(scores, m.Bias.AsType(f32))
	}
	inds := sliceAxis(mlx.Argpartition(mlx.Neg(routing), m.TopK-1, -1), -1, 0, m.TopK)
	chosen := mlx.TakeAlongAxis(scores, inds, -1)
	weights := chosen
	if m.Renorm {
		weights = mlx.Div(chosen, mlx.AddScalar(mlx.Sum(chosen, -1, true), 1e-20))
	}
	weights = mlx.MulScalar(weights, m.Scale)
	down := gatherExperts(x, m.GateE, m.UpE, m.DownE, inds, int32(m.Hidden), m.GateCap, m.UpCap)
	summed := mlx.Sum(mlx.Mul(down.AsType(f32), mlx.ExpandDims(weights, -1)), 2, false)
	var y *mlx.Array
	if m.Shared != nil {
		shared := m.Shared.Forward(x)
		y = mlx.Add(summed.AsType(shared.DType()), shared)
	} else {
		y = summed.AsType(x.DType())
	}
	if m.Steer != nil && m.Alpha != 0 {
		y = mlx.Add(y.AsType(f32), mlx.MulScalar(m.Steer.AsType(f32), m.Alpha)).AsType(y.DType())
	}
	return y
}

func gatherExperts(x *mlx.Array, gate, up, down nn.LinearLayer, indices *mlx.Array, hidden int32, gateCap, upCap float32) *mlx.Array {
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

	hiddenOut := situ(gatherLinear(xFlat, up, idxFlat, doSort), gatherLinear(xFlat, gate, idxFlat, doSort), gateCap, upCap)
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
		if w.GlobalScale != nil {
			return mlx.GatherQMMScaled(x, w.Weight, w.Scales, w.QBiases, nil, idx, true, w.GroupSize, w.Bits, w.Mode, w.GlobalScale, sorted)
		}
		return mlx.GatherQMM(x, w.Weight, w.Scales, w.QBiases, nil, idx, true, w.GroupSize, w.Bits, w.Mode, sorted)
	case *nn.Linear:
		return mlx.GatherMM(x, mlx.Transpose(w.Weight, 0, 2, 1), nil, idx, sorted)
	default:
		panic("raon1 expert projection is not a linear")
	}
}
