package ggml

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestTokenEmbdCosineTopK(t *testing.T) {
	const embd, vocab = 4, 5
	data := make([]float32, embd*vocab)
	// row 0 = [1,0,0,0], row 1 = [1,0,0,0] (identical), row 2 = [0,1,0,0]
	// row 3 = zero (must be skipped, not +Inf)
	data[0] = 1
	data[embd+0] = 1
	data[2*embd+1] = 1
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	w, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	if err := fsggml.WriteGGUF(w, fsggml.KV{
		"general.architecture": "test",
		"general.alignment":    uint32(32),
	}, []*fsggml.Tensor{{
		Name:     "token_embd.weight",
		Kind:     uint32(fsggml.TensorTypeF32),
		Shape:    []uint64{embd, vocab},
		WriterTo: bytes.NewReader(raw),
	}}); err != nil {
		t.Fatal(err)
	}
	w.Close()

	lay, err := InspectTokenEmbd(w.Name(), embd, vocab)
	if err != nil {
		t.Fatal(err)
	}
	if !lay.RowIsToken {
		t.Fatalf("layout: %+v", lay)
	}
	q, err := ReadTokenEmbdRow(lay, 0)
	if err != nil {
		t.Fatal(err)
	}
	top, err := TokenEmbdCosineTopK(lay, q, 0, 3)
	if err != nil {
		t.Fatal(err)
	}
	if len(top) == 0 || top[0].ID != 1 {
		t.Fatalf("expected id 1 first, got %+v", top)
	}
	for _, n := range top {
		if n.ID == 3 {
			t.Fatalf("zero row must be skipped: %+v", top)
		}
		if math.IsInf(float64(n.Score), 0) || math.IsNaN(float64(n.Score)) {
			t.Fatalf("bad score: %+v", n)
		}
	}
}
