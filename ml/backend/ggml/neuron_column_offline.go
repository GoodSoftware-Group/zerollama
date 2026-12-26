package ggml

import (
	"fmt"
	"os"
	"strings"
	"sync"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

type columnCacheKey struct {
	path   string
	layer  int
	expert int // math.MinInt32 for dense / unset shared-vs-routed distinction: use denseExpertUnset
	n      int
}

// denseExpertUnset marks a dense ffn_down cache entry (no expert axis).
const denseExpertUnset = int(^uint(0) >> 1) // MaxInt

var columnCache sync.Map // columnCacheKey -> []float32

// ColumnsFromBytes returns F32 columns at the given indexes along ne[0] of a
// 2D weight {ne0, ne1}. One dequant pass over the matrix fills every requested n.
func ColumnsFromBytes(raw []byte, dtype uint32, ne0, ne1 int, ns []int) (map[int][]float32, error) {
	if ne0 <= 0 || ne1 <= 0 {
		return nil, fmt.Errorf("neuron columns: bad shape %dx%d", ne0, ne1)
	}
	rowBytes := int(fsggml.TensorType(dtype).RowSize(uint64(ne0)))
	if rowBytes <= 0 {
		return nil, fmt.Errorf("neuron columns: unsupported dtype %d", dtype)
	}
	if rowBytes*ne1 > len(raw) {
		return nil, fmt.Errorf("neuron columns: buffer short for shape %dx%d (need %d have %d)", ne0, ne1, rowBytes*ne1, len(raw))
	}
	want := make(map[int]struct{}, len(ns))
	for _, n := range ns {
		if n < 0 || n >= ne0 {
			return nil, fmt.Errorf("neuron columns: index %d out of range [0,%d)", n, ne0)
		}
		want[n] = struct{}{}
	}
	if len(want) == 0 {
		return map[int][]float32{}, nil
	}
	out := make(map[int][]float32, len(want))
	for n := range want {
		out[n] = make([]float32, ne1)
	}
	for e := 0; e < ne1; e++ {
		row := raw[e*rowBytes : (e+1)*rowBytes]
		vals, err := dequantRow(row, dtype, ne0)
		if err != nil {
			return nil, err
		}
		for n := range want {
			out[n][e] = vals[n]
		}
	}
	return out, nil
}

// ColumnsFromGGUF reads blk.{layer}.ffn_down.weight and returns the requested
// columns. Cached for the process by path, layer, and channel.
func ColumnsFromGGUF(path string, layer int, ns []int) (map[int][]float32, error) {
	if layer < 0 {
		return nil, fmt.Errorf("neuron columns: layer %d", layer)
	}
	return columnsFromGGUFTensor(path, layer, denseExpertUnset, "blk.%d.ffn_down.weight", ns)
}

// ExpertColumnsFromGGUF reads one expert's down-projection columns.
// expert >= 0 uses blk.{layer}.ffn_down_exps.weight plane expert.
// expert == -1 (api.ExpertShared) uses blk.{layer}.ffn_down_shexp.weight.
func ExpertColumnsFromGGUF(path string, layer, expert int, ns []int) (map[int][]float32, error) {
	if expert == -1 {
		return columnsFromGGUFTensor(path, layer, expert, "blk.%d.ffn_down_shexp.weight", ns)
	}
	if expert < 0 {
		return nil, fmt.Errorf("neuron columns: expert %d", expert)
	}
	if layer < 0 {
		return nil, fmt.Errorf("neuron columns: layer %d", layer)
	}
	uniq := uniqueInts(ns)
	out := make(map[int][]float32, len(uniq))
	var miss []int
	for _, n := range uniq {
		if v, ok := columnCache.Load(columnCacheKey{path: path, layer: layer, expert: expert, n: n}); ok {
			col := v.([]float32)
			cp := make([]float32, len(col))
			copy(cp, col)
			out[n] = cp
			continue
		}
		miss = append(miss, n)
	}
	if len(miss) == 0 {
		return out, nil
	}
	name := fmt.Sprintf("blk.%d.ffn_down_exps.weight", layer)
	raw, tensor, err := fsggml.ReadTensorBytes(path, name)
	if err != nil {
		return nil, err
	}
	if tensor == nil || len(tensor.Shape) < 3 {
		return nil, fmt.Errorf("neuron columns: %s missing 3D shape", name)
	}
	ne0, ne1, nExpert := int(tensor.Shape[0]), int(tensor.Shape[1]), int(tensor.Shape[2])
	if expert >= nExpert {
		return nil, fmt.Errorf("neuron columns: expert %d out of range [0,%d)", expert, nExpert)
	}
	rowBytes := int(fsggml.TensorType(tensor.Kind).RowSize(uint64(ne0)))
	plane := rowBytes * ne1
	if plane*(expert+1) > len(raw) {
		return nil, fmt.Errorf("neuron columns: %s buffer short for expert %d", name, expert)
	}
	slice := raw[expert*plane : (expert+1)*plane]
	got, err := ColumnsFromBytes(slice, tensor.Kind, ne0, ne1, miss)
	if err != nil {
		return nil, err
	}
	for n, col := range got {
		stored := make([]float32, len(col))
		copy(stored, col)
		columnCache.Store(columnCacheKey{path: path, layer: layer, expert: expert, n: n}, stored)
		cp := make([]float32, len(col))
		copy(cp, col)
		out[n] = cp
	}
	return out, nil
}

func columnsFromGGUFTensor(path string, layer, expertKey int, nameFmt string, ns []int) (map[int][]float32, error) {
	if layer < 0 {
		return nil, fmt.Errorf("neuron columns: layer %d", layer)
	}
	uniq := uniqueInts(ns)
	out := make(map[int][]float32, len(uniq))
	var miss []int
	for _, n := range uniq {
		if v, ok := columnCache.Load(columnCacheKey{path: path, layer: layer, expert: expertKey, n: n}); ok {
			col := v.([]float32)
			cp := make([]float32, len(col))
			copy(cp, col)
			out[n] = cp
			continue
		}
		miss = append(miss, n)
	}
	if len(miss) == 0 {
		return out, nil
	}
	name := fmt.Sprintf(nameFmt, layer)
	raw, tensor, err := fsggml.ReadTensorBytes(path, name)
	if err != nil {
		return nil, err
	}
	if tensor == nil || len(tensor.Shape) < 2 {
		return nil, fmt.Errorf("neuron columns: %s missing 2D shape", name)
	}
	ne0, ne1 := int(tensor.Shape[0]), int(tensor.Shape[1])
	got, err := ColumnsFromBytes(raw, tensor.Kind, ne0, ne1, miss)
	if err != nil {
		return nil, err
	}
	for n, col := range got {
		stored := make([]float32, len(col))
		copy(stored, col)
		columnCache.Store(columnCacheKey{path: path, layer: layer, expert: expertKey, n: n}, stored)
		cp := make([]float32, len(col))
		copy(cp, col)
		out[n] = cp
	}
	return out, nil
}

// ResidualPush is one channel contribution for SumResidualVectors.
type ResidualPush struct {
	Layer  int
	Expert *int // nil = dense; -1 = shared; >=0 = routed expert
	N      int
	Raw    float32
}

// denseNeuronTensorFmt is the full-width down the llama.cpp graph adds.
// mamba and mamba2 store it as ssm_out. rwkv6 and rwkv7 store it as
// channel_mix_value. t5 is the decoder down. t5encoder is the encoder down.
func denseNeuronTensorFmt(arch string) string {
	switch arch {
	case "mamba", "mamba2":
		return "blk.%d.ssm_out.weight"
	case "rwkv6", "rwkv7":
		return "blk.%d.channel_mix_value.weight"
	case "t5":
		return "dec.blk.%d.ffn_down.weight"
	case "t5encoder":
		return "enc.blk.%d.ffn_down.weight"
	default:
		return "blk.%d.ffn_down.weight"
	}
}

func architectureOf(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	g, err := fsggml.DecodeMetadata(f)
	if err != nil {
		return "", err
	}
	return g.KV().Architecture(), nil
}

// SumResidualVectors builds per-layer residual vectors for dense pushes only:
// sum over pushes of raw * W_down[:, n]. Expert pushes are ignored here;
// use SumExpertResidualVectors. The column is the tensor the graph adds.
func SumResidualVectors(path string, pushes []ResidualPush) (map[int][]float32, error) {
	byLayer := map[int][]ResidualPush{}
	for _, p := range pushes {
		if p.Raw == 0 || p.Expert != nil {
			continue
		}
		byLayer[p.Layer] = append(byLayer[p.Layer], p)
	}
	if len(byLayer) == 0 {
		return map[int][]float32{}, nil
	}
	arch, err := architectureOf(path)
	if err != nil {
		return nil, err
	}
	nameFmt := denseNeuronTensorFmt(arch)
	out := make(map[int][]float32, len(byLayer))
	for layer, items := range byLayer {
		ns := make([]int, len(items))
		for i, it := range items {
			ns[i] = it.N
		}
		cols, err := columnsFromGGUFTensor(path, layer, denseExpertUnset, nameFmt, ns)
		// Recurrent Nemotron-H layers have no ffn_down. The graph adds ssm_out.
		if err != nil && (arch == "nemotron_h" || arch == "nemotron_h_moe") && strings.Contains(err.Error(), "not found") {
			cols, err = columnsFromGGUFTensor(path, layer, denseExpertUnset, "blk.%d.ssm_out.weight", ns)
		}
		if err != nil {
			return nil, fmt.Errorf("layer %d: %w", layer, err)
		}
		var sum []float32
		for _, it := range items {
			col := cols[it.N]
			if sum == nil {
				sum = make([]float32, len(col))
			}
			if len(col) != len(sum) {
				return nil, fmt.Errorf("layer %d: column len %d != %d", layer, len(col), len(sum))
			}
			for i := range sum {
				sum[i] += it.Raw * col[i]
			}
		}
		out[layer] = sum
	}
	return out, nil
}

// SumExpertResidualVectors builds layer → expert → residual vector for MoE pushes.
func SumExpertResidualVectors(path string, pushes []ResidualPush) (map[int]map[int][]float32, error) {
	type leKey struct{ layer, expert int }
	by := map[leKey][]ResidualPush{}
	for _, p := range pushes {
		if p.Raw == 0 || p.Expert == nil {
			continue
		}
		k := leKey{layer: p.Layer, expert: *p.Expert}
		by[k] = append(by[k], p)
	}
	out := make(map[int]map[int][]float32)
	for k, items := range by {
		ns := make([]int, len(items))
		for i, it := range items {
			ns[i] = it.N
		}
		cols, err := ExpertColumnsFromGGUF(path, k.layer, k.expert, ns)
		if err != nil {
			return nil, fmt.Errorf("layer %d expert %d: %w", k.layer, k.expert, err)
		}
		var sum []float32
		for _, it := range items {
			col := cols[it.N]
			if sum == nil {
				sum = make([]float32, len(col))
			}
			if len(col) != len(sum) {
				return nil, fmt.Errorf("layer %d expert %d: column len %d != %d", k.layer, k.expert, len(col), len(sum))
			}
			for i := range sum {
				sum[i] += it.Raw * col[i]
			}
		}
		if out[k.layer] == nil {
			out[k.layer] = map[int][]float32{}
		}
		out[k.layer][k.expert] = sum
	}
	return out, nil
}

func uniqueInts(ns []int) []int {
	seen := make(map[int]struct{}, len(ns))
	out := make([]int, 0, len(ns))
	for _, n := range ns {
		if _, ok := seen[n]; ok {
			continue
		}
		seen[n] = struct{}{}
		out = append(out, n)
	}
	return out
}
