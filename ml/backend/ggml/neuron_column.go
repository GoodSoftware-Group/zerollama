package ggml

// #cgo darwin LDFLAGS: -lc++
// #cgo CPPFLAGS: -I${SRCDIR}/ggml/include
// #include <stdint.h>
// #include "ggml.h"
// #include "ggml-backend.h"
import "C"

import (
	"encoding/binary"
	"fmt"
	"math"
	"unsafe"

	"github.com/ollama/ollama/ml"
)

// GatherMatrixColumn returns the F32 column at index n along ne[0] of a 2D weight
// {ne0, ne1}. For ffn_down.weight that is neuron n of size n_embd (=ne[1]).
// Reads under schedMu and dequants one ggml row at a time.
func GatherMatrixColumn(t ml.Tensor, n int) ([]float32, error) {
	gt, ok := t.(*Tensor)
	if !ok || gt == nil || gt.t == nil {
		return nil, fmt.Errorf("neuron column: tensor is not ggml")
	}
	shape := gt.Shape()
	if len(shape) < 2 {
		return nil, fmt.Errorf("neuron column: expected 2D tensor, got shape %v", shape)
	}
	ne0, ne1 := shape[0], shape[1]
	if n < 0 || n >= ne0 {
		return nil, fmt.Errorf("neuron column: index %d out of range [0,%d)", n, ne0)
	}

	gt.b.schedMu.Lock()
	defer gt.b.schedMu.Unlock()
	if gt.b.sched != nil {
		C.ggml_backend_sched_synchronize(gt.b.sched)
	}

	nbytes := int(C.ggml_nbytes(gt.t))
	if nbytes == 0 {
		return nil, fmt.Errorf("neuron column: empty tensor buffer")
	}
	raw := make([]byte, nbytes)
	C.ggml_backend_tensor_get(gt.t, unsafe.Pointer(&raw[0]), 0, C.size_t(nbytes))

	dtype := uint32(gt.t._type)
	rowBytes := int(C.ggml_row_size(dtype, C.int64_t(ne0)))
	if rowBytes <= 0 || rowBytes*ne1 > len(raw) {
		return nil, fmt.Errorf("neuron column: bad row size %d for shape %dx%d nbytes %d", rowBytes, ne0, ne1, len(raw))
	}

	out := make([]float32, ne1)
	for e := 0; e < ne1; e++ {
		row := raw[e*rowBytes : (e+1)*rowBytes]
		vals, err := dequantRow(row, dtype, ne0)
		if err != nil {
			return nil, err
		}
		out[e] = vals[n]
	}
	return out, nil
}

// GatherExpertMatrixColumn returns column n of expert e from a 3D weight
// {ne0=n_ff, ne1=n_embd, ne2=n_expert}.
func GatherExpertMatrixColumn(t ml.Tensor, expert, n int) ([]float32, error) {
	gt, ok := t.(*Tensor)
	if !ok || gt == nil || gt.t == nil {
		return nil, fmt.Errorf("neuron column: tensor is not ggml")
	}
	shape := gt.Shape()
	if len(shape) < 3 {
		return nil, fmt.Errorf("neuron column: expected 3D tensor, got shape %v", shape)
	}
	ne0, ne1, nExpert := shape[0], shape[1], shape[2]
	if expert < 0 || expert >= nExpert {
		return nil, fmt.Errorf("neuron column: expert %d out of range [0,%d)", expert, nExpert)
	}
	if n < 0 || n >= ne0 {
		return nil, fmt.Errorf("neuron column: index %d out of range [0,%d)", n, ne0)
	}

	gt.b.schedMu.Lock()
	defer gt.b.schedMu.Unlock()
	if gt.b.sched != nil {
		C.ggml_backend_sched_synchronize(gt.b.sched)
	}

	nbytes := int(C.ggml_nbytes(gt.t))
	if nbytes == 0 {
		return nil, fmt.Errorf("neuron column: empty tensor buffer")
	}
	raw := make([]byte, nbytes)
	C.ggml_backend_tensor_get(gt.t, unsafe.Pointer(&raw[0]), 0, C.size_t(nbytes))

	dtype := uint32(gt.t._type)
	rowBytes := int(C.ggml_row_size(dtype, C.int64_t(ne0)))
	plane := rowBytes * ne1
	if plane*(expert+1) > len(raw) {
		return nil, fmt.Errorf("neuron column: buffer short for expert %d", expert)
	}
	slice := raw[expert*plane : (expert+1)*plane]
	out := make([]float32, ne1)
	for e := 0; e < ne1; e++ {
		row := slice[e*rowBytes : (e+1)*rowBytes]
		vals, err := dequantRow(row, dtype, ne0)
		if err != nil {
			return nil, err
		}
		out[e] = vals[n]
	}
	return out, nil
}

func dequantRow(row []byte, dtype uint32, ne0 int) ([]float32, error) {
	switch dtype {
	case C.GGML_TYPE_F32:
		if len(row) < ne0*4 {
			return nil, fmt.Errorf("f32 row short")
		}
		out := make([]float32, ne0)
		for i := 0; i < ne0; i++ {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(row[i*4:]))
		}
		return out, nil
	case 4:
		// Offline GGUF bytes: Ollama raw MXFP4. ConvertToF32Err swaps then dequants.
		return ConvertToF32Err(row, 4, uint64(ne0))
	default:
		return ConvertToF32Err(row, dtype, uint64(ne0))
	}
}
