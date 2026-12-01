package raon1

import (
	"fmt"
	"math"

	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// mhc is one stream mixer. route, aggregate, and mix follow the reference
// ops: a sinkhorn residual on the stream, then a weighted sum, then the
// branch written back across the streams.
type mhc struct {
	PhiPre, PhiPost, PhiZ       *mlx.Array
	AlphaPre, AlphaPost, AlphaZ *mlx.Array
	BPre, BPost, BZ             *mlx.Array
	Eta                         *mlx.Array
	Helmert, ChartC, Eye        *mlx.Array
	Streams                     int
	PostFactor                  float32
	Eps                         float32
}

func loadMHC(tensors map[string]*mlx.Array, path string, cfg *Config) (*mhc, error) {
	need := func(name string) (*mlx.Array, error) {
		w := tensors[path+"."+name]
		if w == nil {
			return nil, fmt.Errorf("missing %s.%s", path, name)
		}
		return w, nil
	}
	pre, err := need("phi_pre")
	if err != nil {
		return nil, err
	}
	post, err := need("phi_post")
	if err != nil {
		return nil, err
	}
	phiZ, err := need("res.phi_z")
	if err != nil {
		return nil, err
	}
	bPre, err := need("b_pre")
	if err != nil {
		return nil, err
	}
	bPost, err := need("b_post")
	if err != nil {
		return nil, err
	}
	bZ, err := need("res.b_z")
	if err != nil {
		return nil, err
	}
	alphaPre, err := need("alpha_pre")
	if err != nil {
		return nil, err
	}
	alphaPost, err := need("alpha_post")
	if err != nil {
		return nil, err
	}
	alphaZ, err := need("res.alpha_z")
	if err != nil {
		return nil, err
	}
	eta, err := need("res.eta")
	if err != nil {
		return nil, err
	}

	n := cfg.MHCStreams
	width := n * cfg.HiddenSize
	zrows := (n - 1) * (n - 1)
	if pre.Dim(0) != n || post.Dim(0) != n || pre.Dim(1) != width || post.Dim(1) != width || phiZ.Dim(1) != width {
		return nil, fmt.Errorf("%s phi shape does not match %d streams", path, n)
	}
	if phiZ.Dim(0) != zrows || bZ.Size() != zrows || bPre.Size() != n || bPost.Size() != n {
		return nil, fmt.Errorf("%s bias shape does not match %d streams", path, n)
	}
	if alphaPre.Size() != 1 || alphaPost.Size() != 1 || alphaZ.Size() != 1 || eta.Size() != 1 {
		return nil, fmt.Errorf("%s scales must be scalars", path)
	}

	eye := make([]float32, n*n)
	for i := 0; i < n; i++ {
		eye[i*n+i] = 1
	}
	return &mhc{
		PhiPre: pre, PhiPost: post, PhiZ: phiZ,
		AlphaPre: alphaPre, AlphaPost: alphaPost, AlphaZ: alphaZ,
		BPre: bPre, BPost: bPost, BZ: bZ, Eta: eta,
		Helmert:    mlx.FromValues(helmertValues(n), n, n-1),
		ChartC:     mlx.FromValues(chartValues(n), n, n),
		Eye:        mlx.FromValues(eye, n, n),
		Streams:    n,
		PostFactor: cfg.MHCPostFactor,
		Eps:        cfg.MHCSelectorEps,
	}, nil
}

func helmertValues(n int) []float32 {
	cols := n - 1
	out := make([]float32, n*cols)
	for i := 0; i < n; i++ {
		for k := 1; k < n; k++ {
			v := 0.0
			switch {
			case i < k:
				v = 1
			case i == k:
				v = -float64(k)
			}
			v /= math.Sqrt(float64(k * (k + 1)))
			out[i*cols+k-1] = float32(v)
		}
	}
	return out
}

func chartValues(n int) []float32 {
	out := make([]float32, n*n)
	inv := 1 / float32(n)
	for i := 0; i < n; i++ {
		for j := 0; j < n; j++ {
			v := inv
			if i == j {
				v += 1
			}
			out[i*n+j] = 0.5 * v
		}
	}
	return out
}

func (m *mhc) route(rows *mlx.Array) (pre, post, residual *mlx.Array) {
	f32 := mlx.DTypeFloat32
	n := m.Streams
	flat := rows.Reshape(rows.Dim(0), n*rows.Dim(2))
	flat32 := flat.AsType(f32)
	inv := mlx.RSqrt(mlx.Add(mlx.Mean(mlx.Mul(flat32, flat32), -1, true), mlx.FromValue(m.Eps)))
	phi := mlx.Concatenate([]*mlx.Array{m.PhiPre, m.PhiPost, m.PhiZ}, 0)
	z := mlx.Mul(mlx.Matmul(flat, mlx.Transpose(phi.AsType(flat.DType()), 1, 0)).AsType(f32), inv)

	pre = mlx.Sigmoid(mlx.Add(mlx.Mul(sliceAxis(z, 1, 0, n), m.AlphaPre.AsType(f32)), m.BPre.AsType(f32)))
	post = mlx.MulScalar(mlx.Sigmoid(mlx.Add(
		mlx.Mul(sliceAxis(z, 1, n, 2*n), m.AlphaPost.AsType(f32)),
		m.BPost.AsType(f32),
	)), m.PostFactor)
	chart := mlx.Add(mlx.Mul(sliceAxis(z, 1, 2*n, z.Dim(1)), m.AlphaZ.AsType(f32)), m.BZ.AsType(f32))
	chart = chart.Reshape(rows.Dim(0), n-1, n-1)
	left := mlx.Matmul(mlx.ExpandDims(m.Helmert, 0), chart)
	e := mlx.Matmul(left, mlx.ExpandDims(mlx.Transpose(m.Helmert, 1, 0), 0))
	rho := mlx.Maximum(mlx.Neg(mlx.Div(e, m.ChartC)).MaxAxis(-1, false).MaxAxis(-1, false), mlx.FromValue(float32(0)))
	denom := mlx.AddScalar(mlx.ExpandDims(mlx.ExpandDims(rho, -1), -1), 1)
	sink := mlx.Add(m.ChartC, mlx.Div(e, denom))
	gamma := mlx.Sigmoid(m.Eta.AsType(f32))
	residual = mlx.Add(mlx.Mul(mlx.Sub(mlx.FromValue(float32(1)), gamma), m.Eye), mlx.Mul(gamma, sink))
	return pre, post, residual
}

func (m *mhc) aggregate(stream, pre *mlx.Array) *mlx.Array {
	sum := mlx.Sum(mlx.Mul(stream.AsType(mlx.DTypeFloat32), mlx.ExpandDims(pre, -1)), -2, false)
	return sum.AsType(stream.DType())
}

func (m *mhc) mix(stream, branch, post, residual *mlx.Array) *mlx.Array {
	f32 := mlx.DTypeFloat32
	mixed := mlx.Add(
		mlx.Matmul(residual, stream.AsType(f32)),
		mlx.Mul(mlx.ExpandDims(post, -1), mlx.ExpandDims(branch.AsType(f32), 1)),
	)
	return mixed.AsType(stream.DType())
}
