package ggml

import (
	"encoding/binary"
	"fmt"
	"math"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

// ColumnNormsFromBytes returns the L2 norm of every column along ne[0] of a
// 2D weight matrix {ne0, ne1} (ggml layout). For ffn_down.weight that is one
// norm per MLP channel. Dequants each row once.
func ColumnNormsFromBytes(raw []byte, dtype uint32, ne0, ne1 int) ([]float32, error) {
	if ne0 <= 0 || ne1 <= 0 {
		return nil, fmt.Errorf("neuron column norms: bad shape %dx%d", ne0, ne1)
	}
	rowBytes := int(fsggml.TensorType(dtype).RowSize(uint64(ne0)))
	if rowBytes <= 0 {
		return nil, fmt.Errorf("neuron column norms: unsupported dtype %d", dtype)
	}
	if rowBytes*ne1 > len(raw) {
		return nil, fmt.Errorf("neuron column norms: buffer short for shape %dx%d (need %d have %d)", ne0, ne1, rowBytes*ne1, len(raw))
	}

	sumsq := make([]float64, ne0)
	for e := 0; e < ne1; e++ {
		row := raw[e*rowBytes : (e+1)*rowBytes]
		vals, err := dequantRow(row, dtype, ne0)
		if err != nil {
			return nil, err
		}
		for n := 0; n < ne0; n++ {
			v := float64(vals[n])
			sumsq[n] += v * v
		}
	}
	out := make([]float32, ne0)
	for n := 0; n < ne0; n++ {
		out[n] = float32(math.Sqrt(sumsq[n]))
	}
	return out, nil
}

// ColumnNormsFromGGUF reads blk.{layer}.ffn_down.weight from path and returns
// per-channel L2 norms. Offline: no scheduler lock and no loaded runner.
func ColumnNormsFromGGUF(path string, layer int) ([]float32, error) {
	if layer < 0 {
		return nil, fmt.Errorf("neuron column norms: layer %d", layer)
	}
	return ColumnNormsFromNamedGGUF(path, fmt.Sprintf("blk.%d.ffn_down.weight", layer))
}

// ColumnNormsFromNamedGGUF reads one 2D weight by tensor name.
func ColumnNormsFromNamedGGUF(path, name string) ([]float32, error) {
	raw, tensor, err := fsggml.ReadTensorBytes(path, name)
	if err != nil {
		return nil, err
	}
	if tensor == nil || len(tensor.Shape) < 2 {
		return nil, fmt.Errorf("neuron column norms: %s missing 2D shape", name)
	}
	ne0, ne1 := int(tensor.Shape[0]), int(tensor.Shape[1])
	return ColumnNormsFromBytes(raw, tensor.Kind, ne0, ne1)
}

// ExpertColumnNormsFromGGUF returns per-channel L2 norms for one MoE expert.
// expert >= 0 uses ffn_down_exps plane expert; expert == -1 uses ffn_down_shexp.
func ExpertColumnNormsFromGGUF(path string, layer, expert int) ([]float32, error) {
	if layer < 0 {
		return nil, fmt.Errorf("neuron column norms: layer %d", layer)
	}
	if expert == -1 {
		name := fmt.Sprintf("blk.%d.ffn_down_shexp.weight", layer)
		raw, tensor, err := fsggml.ReadTensorBytes(path, name)
		if err != nil {
			return nil, err
		}
		if tensor == nil || len(tensor.Shape) < 2 {
			return nil, fmt.Errorf("neuron column norms: %s missing 2D shape", name)
		}
		return ColumnNormsFromBytes(raw, tensor.Kind, int(tensor.Shape[0]), int(tensor.Shape[1]))
	}
	if expert < 0 {
		return nil, fmt.Errorf("neuron column norms: expert %d", expert)
	}
	name := fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer)
	raw, tensor, err := fsggml.ReadTensorBytes(path, name)
	if err != nil {
		return nil, err
	}
	if tensor == nil || len(tensor.Shape) < 3 {
		return nil, fmt.Errorf("neuron column norms: %s missing 3D shape", name)
	}
	ne0, ne1, nExpert := int(tensor.Shape[0]), int(tensor.Shape[1]), int(tensor.Shape[2])
	if expert >= nExpert {
		return nil, fmt.Errorf("neuron column norms: expert %d out of range [0,%d)", expert, nExpert)
	}
	rowBytes := int(fsggml.TensorType(tensor.Kind).RowSize(uint64(ne0)))
	plane := rowBytes * ne1
	if plane*(expert+1) > len(raw) {
		return nil, fmt.Errorf("neuron column norms: %s buffer short for expert %d", name, expert)
	}
	return ColumnNormsFromBytes(raw[expert*plane:(expert+1)*plane], tensor.Kind, ne0, ne1)
}

// RawForWrittenLength converts a desired residual write length L into the
// activation constant raw for a column of the given L2 norm.
// Sign is applied by the caller (pass signed L or multiply afterwards).
func RawForWrittenLength(writtenLength, columnNorm float32) (float32, error) {
	if columnNorm <= 0 || math.IsNaN(float64(columnNorm)) || math.IsInf(float64(columnNorm), 0) {
		return 0, fmt.Errorf("column norm %v is not usable", columnNorm)
	}
	return writtenLength / columnNorm, nil
}

// WrittenLength is |raw| * columnNorm.
func WrittenLength(raw, columnNorm float32) float32 {
	if raw < 0 {
		raw = -raw
	}
	return raw * columnNorm
}

// f32ColumnNormsFromMatrix is a test helper: row-major ne0×ne1 F32 blob.
func f32ColumnNormsFromMatrix(data []float32, ne0, ne1 int) ([]float32, error) {
	buf := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return ColumnNormsFromBytes(buf, uint32(fsggml.TensorTypeF32), ne0, ne1)
}
