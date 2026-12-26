package ggml

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

func TestColumnsFromBytesF32(t *testing.T) {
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
	got, err := ColumnsFromBytes(raw, uint32(fsggml.TensorTypeF32), ne0, ne1, []int{0, 2})
	if err != nil {
		t.Fatal(err)
	}
	// column 0: 0,4,8
	want0 := []float32{0, 4, 8}
	want2 := []float32{2, 6, 10}
	for i := range want0 {
		if got[0][i] != want0[i] || got[2][i] != want2[i] {
			t.Fatalf("got[0]=%v got[2]=%v want0=%v want2=%v", got[0], got[2], want0, want2)
		}
	}
}

func TestExpertColumnsFromBytesPlane(t *testing.T) {
	const ne0, ne1, nExpert = 4, 3, 2
	// expert 1 plane: same layout as TestColumnsFromBytesF32
	data := make([]float32, ne0*ne1*nExpert)
	for e := 0; e < nExpert; e++ {
		for row := 0; row < ne1; row++ {
			for i := 0; i < ne0; i++ {
				data[e*ne0*ne1+row*ne0+i] = float32(e*100 + row*ne0 + i)
			}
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
		Name:     "blk.0.ffn_down_exps.weight",
		Kind:     uint32(fsggml.TensorTypeF32),
		Shape:    []uint64{ne0, ne1, nExpert},
		WriterTo: bytes.NewReader(raw),
	}}
	if err := fsggml.WriteGGUF(w, fsggml.KV{
		"general.architecture": "qwen3moe",
		"general.alignment":    uint32(32),
	}, ts); err != nil {
		t.Fatal(err)
	}
	w.Close()
	got, err := ExpertColumnsFromGGUF(w.Name(), 0, 1, []int{0})
	if err != nil {
		t.Fatal(err)
	}
	// expert 1 column 0: 100, 104, 108
	want := []float32{100, 104, 108}
	for i := range want {
		if got[0][i] != want[i] {
			t.Fatalf("got %v want %v", got[0], want)
		}
	}
}

func TestSumResidualVectorsUsesGraphTensor(t *testing.T) {
	const ne0, ne1 = 2, 2
	plane := func(base float32) []byte {
		data := []float32{base, base + 1, base + 2, base + 3}
		raw := make([]byte, len(data)*4)
		for i, v := range data {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		return raw
	}
	cases := []struct {
		arch string
		name string
		base float32
	}{
		{arch: "mamba", name: "blk.0.ssm_out.weight", base: 10},
		{arch: "mamba2", name: "blk.0.ssm_out.weight", base: 20},
		{arch: "rwkv6", name: "blk.0.channel_mix_value.weight", base: 30},
		{arch: "rwkv7", name: "blk.0.channel_mix_value.weight", base: 40},
		{arch: "t5", name: "dec.blk.0.ffn_down.weight", base: 50},
		{arch: "t5encoder", name: "enc.blk.0.ffn_down.weight", base: 60},
	}
	for _, tc := range cases {
		t.Run(tc.arch, func(t *testing.T) {
			w, err := os.CreateTemp(t.TempDir(), "*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			ts := []*fsggml.Tensor{{
				Name:     tc.name,
				Kind:     uint32(fsggml.TensorTypeF32),
				Shape:    []uint64{ne0, ne1},
				WriterTo: bytes.NewReader(plane(tc.base)),
			}}
			// A blk.0.ffn_down with a different column must not be the one read.
			if tc.arch != "llama" {
				ts = append(ts, &fsggml.Tensor{
					Name:     "blk.0.ffn_down.weight",
					Kind:     uint32(fsggml.TensorTypeF32),
					Shape:    []uint64{ne0, ne1},
					WriterTo: bytes.NewReader(plane(1)),
				})
			}
			if err := fsggml.WriteGGUF(w, fsggml.KV{
				"general.architecture": tc.arch,
				"general.alignment":    uint32(32),
			}, ts); err != nil {
				t.Fatal(err)
			}
			w.Close()
			got, err := SumResidualVectors(w.Name(), []ResidualPush{{Layer: 0, N: 0, Raw: 1}})
			if err != nil {
				t.Fatal(err)
			}
			want := []float32{tc.base, tc.base + 2}
			sum := got[0]
			if len(sum) != len(want) {
				t.Fatalf("len %d", len(sum))
			}
			for i := range want {
				if sum[i] != want[i] {
					t.Fatalf("got %v want %v", sum, want)
				}
			}
		})
	}
}

func TestSumResidualVectorsNemotronRecurrent(t *testing.T) {
	const ne0, ne1 = 2, 2
	plane := func(base float32) []byte {
		data := []float32{base, base + 1, base + 2, base + 3}
		raw := make([]byte, len(data)*4)
		for i, v := range data {
			binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
		}
		return raw
	}
	for _, arch := range []string{"nemotron_h", "nemotron_h_moe"} {
		t.Run(arch+" ssm", func(t *testing.T) {
			w, err := os.CreateTemp(t.TempDir(), "*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			if err := fsggml.WriteGGUF(w, fsggml.KV{
				"general.architecture": arch,
				"general.alignment":    uint32(32),
			}, []*fsggml.Tensor{{
				Name:     "blk.0.ssm_out.weight",
				Kind:     uint32(fsggml.TensorTypeF32),
				Shape:    []uint64{ne0, ne1},
				WriterTo: bytes.NewReader(plane(8)),
			}}); err != nil {
				t.Fatal(err)
			}
			w.Close()
			got, err := SumResidualVectors(w.Name(), []ResidualPush{{Layer: 0, N: 0, Raw: 1}})
			if err != nil {
				t.Fatal(err)
			}
			want := []float32{8, 10}
			if len(got[0]) != len(want) || got[0][0] != want[0] || got[0][1] != want[1] {
				t.Fatalf("got %v want %v", got[0], want)
			}
		})
		t.Run(arch+" ffn", func(t *testing.T) {
			w, err := os.CreateTemp(t.TempDir(), "*.gguf")
			if err != nil {
				t.Fatal(err)
			}
			defer w.Close()
			if err := fsggml.WriteGGUF(w, fsggml.KV{
				"general.architecture": arch,
				"general.alignment":    uint32(32),
			}, []*fsggml.Tensor{
				{
					Name:     "blk.0.ffn_down.weight",
					Kind:     uint32(fsggml.TensorTypeF32),
					Shape:    []uint64{ne0, ne1},
					WriterTo: bytes.NewReader(plane(2)),
				},
				{
					Name:     "blk.0.ssm_out.weight",
					Kind:     uint32(fsggml.TensorTypeF32),
					Shape:    []uint64{ne0, ne1},
					WriterTo: bytes.NewReader(plane(8)),
				},
			}); err != nil {
				t.Fatal(err)
			}
			w.Close()
			got, err := SumResidualVectors(w.Name(), []ResidualPush{{Layer: 0, N: 0, Raw: 1}})
			if err != nil {
				t.Fatal(err)
			}
			want := []float32{2, 4}
			if len(got[0]) != len(want) || got[0][0] != want[0] || got[0][1] != want[1] {
				t.Fatalf("got %v want %v", got[0], want)
			}
		})
	}
}

func TestSumResidualVectorsFromGGUF(t *testing.T) {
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
		Name:     "blk.1.ffn_down.weight",
		Kind:     uint32(fsggml.TensorTypeF32),
		Shape:    []uint64{ne0, ne1},
		WriterTo: bytes.NewReader(raw),
	}}
	if err := fsggml.WriteGGUF(w, fsggml.KV{
		"general.architecture": "llama",
		"general.alignment":    uint32(32),
	}, ts); err != nil {
		t.Fatal(err)
	}
	w.Close()

	got, err := SumResidualVectors(w.Name(), []ResidualPush{
		{Layer: 1, N: 2, Raw: 2},
		{Layer: 1, N: 0, Raw: 1},
	})
	if err != nil {
		t.Fatal(err)
	}
	sum := got[1]
	// 1*(0,4,8) + 2*(2,6,10) = (0,4,8)+(4,12,20) = (4,16,28)
	want := []float32{4, 16, 28}
	if len(sum) != len(want) {
		t.Fatalf("len %d", len(sum))
	}
	for i := range want {
		if sum[i] != want[i] {
			t.Fatalf("got %v want %v", sum, want)
		}
	}
}
