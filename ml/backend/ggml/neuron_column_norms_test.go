package ggml

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestColumnNormsFromBytesF32(t *testing.T) {
	const ne0, ne1 = 4, 3
	data := make([]float32, ne0*ne1)
	// column n=0: 0,4,8 → || || = sqrt(0+16+64)=sqrt(80)
	// column n=2: 2,6,10 → sqrt(4+36+100)=sqrt(140)
	for e := 0; e < ne1; e++ {
		for i := 0; i < ne0; i++ {
			data[e*ne0+i] = float32(e*ne0 + i)
		}
	}
	got, err := f32ColumnNormsFromMatrix(data, ne0, ne1)
	if err != nil {
		t.Fatal(err)
	}
	want0 := float32(math.Sqrt(0 + 16 + 64))
	want2 := float32(math.Sqrt(4 + 36 + 100))
	if math.Abs(float64(got[0]-want0)) > 1e-5 || math.Abs(float64(got[2]-want2)) > 1e-5 {
		t.Fatalf("got %v want[0]=%v want[2]=%v", got, want0, want2)
	}

	raw, err := RawForWrittenLength(8, got[2])
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(float64(WrittenLength(raw, got[2])-8)) > 1e-4 {
		t.Fatalf("roundtrip written length: raw=%v norm=%v product=%v", raw, got[2], WrittenLength(raw, got[2]))
	}
}

func TestColumnNormsFromGGUF(t *testing.T) {
	const ne0, ne1 = 4, 3
	data := make([]float32, ne0*ne1)
	for e := 0; e < ne1; e++ {
		for i := 0; i < ne0; i++ {
			data[e*ne0+i] = float32(e*ne0 + i)
		}
	}
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}

	w, err := os.CreateTemp(t.TempDir(), "*.gguf")
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	ts := []*fsggml.Tensor{{
		Name:     "blk.9.ffn_down.weight",
		Kind:     uint32(fsggml.TensorTypeF32),
		Shape:    []uint64{ne0, ne1},
		WriterTo: bytes.NewReader(raw),
	}}
	if err := fsggml.WriteGGUF(w, fsggml.KV{
		"general.architecture": "qwen3",
		"general.alignment":    uint32(32),
	}, ts); err != nil {
		t.Fatal(err)
	}
	w.Close()

	got, err := ColumnNormsFromGGUF(w.Name(), 9)
	if err != nil {
		t.Fatal(err)
	}
	want, err := f32ColumnNormsFromMatrix(data, ne0, ne1)
	if err != nil {
		t.Fatal(err)
	}
	for i := range want {
		if math.Abs(float64(got[i]-want[i])) > 1e-5 {
			t.Fatalf("got %v want %v", got, want)
		}
	}
}
