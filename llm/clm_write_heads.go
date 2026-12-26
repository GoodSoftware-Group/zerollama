package llm

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/ollama/ollama/fs/ggml"
)

// WriteCLMHeadsGGUF writes a heads-only GGUF matching scripts/convert_clm_heads_to_gguf.py.
func WriteCLMHeadsGGUF(path string, h *CLMHeads) error {
	if h == nil {
		return fmt.Errorf("nil heads")
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer f.Close()

	kv := ggml.KV{
		"general.architecture": "clm",
		"general.name":         "clm-heads",
		"general.alignment":    uint32(32),
		"hidden_size":          uint32(h.Hidden),
		"width":                uint32(h.Width),
		"depth":                uint32(h.Depth),
		"projection_dim":       uint32(h.Proj),
		"activation":           h.Act,
		"layernorm":            h.LN,
		"residual":             h.Resid,
		"logit_scale":          float32(math.Log(float64(h.Scale))),
	}
	if h.Scale <= 0 {
		kv["logit_scale"] = float32(0)
	}

	var ts []*ggml.Tensor
	ts = append(ts, clmLinearTensors("clm.state.", h.state)...)
	ts = append(ts, clmLinearTensors("clm.action.", h.action)...)
	if err := ggml.WriteGGUF(f, kv, ts); err != nil {
		return err
	}
	// WHY invalidate: LoadCLMHeads caches by path+mtime; force a miss if mtime
	// granularity would otherwise keep the previous weights.
	InvalidateCLMHeads(path)
	return nil
}

func clmLinearTensors(prefix string, m clmMLP) []*ggml.Tensor {
	out := []*ggml.Tensor{
		f32Tensor(prefix+"inp.weight", m.inp.out, m.inp.in, m.inp.w),
		f32Tensor(prefix+"inp.bias", m.inp.out, 0, m.inp.b),
	}
	for i, lin := range m.hidden {
		p := fmt.Sprintf("%shidden.%d.", prefix, i)
		out = append(out,
			f32Tensor(p+"weight", lin.out, lin.in, lin.w),
			f32Tensor(p+"bias", lin.out, 0, lin.b),
		)
		if i < len(m.norms) {
			out = append(out,
				f32Tensor(fmt.Sprintf("%snorms.%d.weight", prefix, i), len(m.norms[i]), 0, m.norms[i]),
				f32Tensor(fmt.Sprintf("%snorms.%d.bias", prefix, i), len(m.normB[i]), 0, m.normB[i]),
			)
		}
	}
	out = append(out,
		f32Tensor(prefix+"out.weight", m.out.out, m.out.in, m.out.w),
		f32Tensor(prefix+"out.bias", m.out.out, 0, m.out.b),
	)
	return out
}

func f32Tensor(name string, rows, cols int, data []float32) *ggml.Tensor {
	shape := []uint64{uint64(len(data))}
	if cols > 0 {
		// Match convert script / PyTorch (out, in) stored as shape [ne0=cols?, ne1=rows?] —
		// gguf-py writes numpy (out, in); LoadCLMLinear checks element count.
		shape = []uint64{uint64(cols), uint64(rows)}
	}
	buf := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(buf[i*4:], math.Float32bits(v))
	}
	return &ggml.Tensor{
		Name:     name,
		Kind:     uint32(ggml.TensorTypeF32),
		Shape:    shape,
		WriterTo: bytes.NewReader(buf),
	}
}
