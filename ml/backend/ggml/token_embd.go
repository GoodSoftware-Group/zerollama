package ggml

import (
	"fmt"
	"io"
	"math"
	"os"
	"strings"

	fsggml "github.com/ollama/ollama/fs/ggml"
)

// TokenEmbdLayout describes token_embd.weight orientation for atlas cosine.
type TokenEmbdLayout struct {
	Path      string
	Kind      uint32
	Ne0       int // contiguous row length in ggml layout
	Ne1       int // number of rows
	Embd      int // embedding length
	Vocab     int // number of token rows
	SizeBytes int64
	// RowIsToken is true when ne[0]==embd and ne[1]==vocab (llama.cpp default).
	RowIsToken bool
}

// InspectTokenEmbd opens path and reports token_embd.weight layout.
// embd and vocabLen come from GGUF KV / tokenizer; both must be > 0 to validate axes.
func InspectTokenEmbd(path string, embd, vocabLen int) (TokenEmbdLayout, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return TokenEmbdLayout{}, fmt.Errorf("token embd: empty path")
	}
	f, err := os.Open(path)
	if err != nil {
		return TokenEmbdLayout{}, err
	}
	defer f.Close()

	meta, err := fsggml.Decode(f, 0)
	if err != nil {
		return TokenEmbdLayout{}, err
	}
	meta, err = fsggml.MergeSplits(path, meta)
	if err != nil {
		return TokenEmbdLayout{}, err
	}

	var tensor *fsggml.Tensor
	for _, t := range meta.Tensors().Items() {
		if t != nil && t.Name == "token_embd.weight" {
			tensor = t
			break
		}
	}
	if tensor == nil || len(tensor.Shape) < 2 {
		return TokenEmbdLayout{}, fmt.Errorf("token_embd.weight missing or not 2D")
	}
	ne0, ne1 := int(tensor.Shape[0]), int(tensor.Shape[1])
	lay := TokenEmbdLayout{
		Path:      path,
		Kind:      tensor.Kind,
		Ne0:       ne0,
		Ne1:       ne1,
		Embd:      embd,
		Vocab:     vocabLen,
		SizeBytes: int64(tensor.Size()),
	}
	if embd > 0 && vocabLen > 0 && ne0 == embd && ne1 == vocabLen {
		lay.RowIsToken = true
	}
	return lay, nil
}

// ReadTokenEmbdRow returns the F32 embedding for token id when RowIsToken.
func ReadTokenEmbdRow(lay TokenEmbdLayout, tokenID int) ([]float32, error) {
	if !lay.RowIsToken {
		return nil, fmt.Errorf("token embd: axes do not match embedding_length × vocab")
	}
	if tokenID < 0 || tokenID >= lay.Ne1 {
		return nil, fmt.Errorf("token embd: id %d out of range [0,%d)", tokenID, lay.Ne1)
	}
	return readMatrixRow(lay.Path, "token_embd.weight", lay.Kind, lay.Ne0, lay.Ne1, tokenID)
}

// CosineNeighbor is one token embedding neighbor.
type CosineNeighbor struct {
	ID    int
	Score float32
}

// TokenEmbdCosineTopK streams every token row once and keeps the top-k cosine
// scores against query (length must equal embd / ne0). Skips the query token id.
func TokenEmbdCosineTopK(lay TokenEmbdLayout, query []float32, queryID, k int) ([]CosineNeighbor, error) {
	if !lay.RowIsToken {
		return nil, fmt.Errorf("token embd: axes do not match embedding_length × vocab")
	}
	if k <= 0 {
		return nil, fmt.Errorf("token embd: k must be positive")
	}
	if len(query) != lay.Ne0 {
		return nil, fmt.Errorf("token embd: query len %d want %d", len(query), lay.Ne0)
	}
	qNorm := l2(query)
	if qNorm == 0 || math.IsNaN(float64(qNorm)) {
		return nil, fmt.Errorf("token embd: query norm is zero")
	}

	f, tensor, base, err := openNamedTensor(lay.Path, "token_embd.weight")
	if err != nil {
		return nil, err
	}
	defer f.Close()

	rowBytes := int(fsggml.TensorType(lay.Kind).RowSize(uint64(lay.Ne0)))
	if rowBytes <= 0 {
		return nil, fmt.Errorf("token embd: unsupported dtype %d", lay.Kind)
	}
	buf := make([]byte, rowBytes)
	top := make([]CosineNeighbor, 0, k)

	for id := 0; id < lay.Ne1; id++ {
		if id == queryID {
			continue
		}
		off := tensor.AbsoluteOffset(base) + int64(id)*int64(rowBytes)
		if _, err := f.Seek(off, io.SeekStart); err != nil {
			return nil, err
		}
		if _, err := io.ReadFull(f, buf); err != nil {
			return nil, fmt.Errorf("token embd: read row %d: %w", id, err)
		}
		row, err := dequantRow(buf, lay.Kind, lay.Ne0)
		if err != nil {
			return nil, err
		}
		rn := l2(row)
		if rn == 0 || math.IsNaN(float64(rn)) || math.IsInf(float64(rn), 0) {
			continue
		}
		score := dot(query, row) / (qNorm * rn)
		if math.IsNaN(float64(score)) || math.IsInf(float64(score), 0) {
			continue
		}
		top = insertTopK(top, CosineNeighbor{ID: id, Score: score}, k)
	}
	return top, nil
}

func openNamedTensor(path, name string) (*os.File, *fsggml.Tensor, uint64, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, 0, err
	}
	meta, err := fsggml.Decode(f, 0)
	if err != nil {
		f.Close()
		return nil, nil, 0, err
	}
	meta, err = fsggml.MergeSplits(path, meta)
	if err != nil {
		f.Close()
		return nil, nil, 0, err
	}
	var tensor *fsggml.Tensor
	for _, t := range meta.Tensors().Items() {
		if t != nil && t.Name == name {
			tensor = t
			break
		}
	}
	if tensor == nil {
		f.Close()
		return nil, nil, 0, fmt.Errorf("tensor %q not found", name)
	}
	dataPath := tensor.DataPath(path)
	if dataPath != path {
		f.Close()
		f, err = os.Open(dataPath)
		if err != nil {
			return nil, nil, 0, err
		}
	}
	return f, tensor, meta.Tensors().Offset, nil
}

func readMatrixRow(path, name string, kind uint32, ne0, ne1, row int) ([]float32, error) {
	if row < 0 || row >= ne1 {
		return nil, fmt.Errorf("row %d out of range [0,%d)", row, ne1)
	}
	f, tensor, base, err := openNamedTensor(path, name)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	rowBytes := int(fsggml.TensorType(kind).RowSize(uint64(ne0)))
	if rowBytes <= 0 {
		return nil, fmt.Errorf("unsupported dtype %d", kind)
	}
	off := tensor.AbsoluteOffset(base) + int64(row)*int64(rowBytes)
	if _, err := f.Seek(off, io.SeekStart); err != nil {
		return nil, err
	}
	buf := make([]byte, rowBytes)
	if _, err := io.ReadFull(f, buf); err != nil {
		return nil, err
	}
	return dequantRow(buf, kind, ne0)
}

func l2(v []float32) float32 {
	var s float64
	for _, x := range v {
		s += float64(x) * float64(x)
	}
	return float32(math.Sqrt(s))
}

func dot(a, b []float32) float32 {
	var s float64
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	for i := 0; i < n; i++ {
		s += float64(a[i]) * float64(b[i])
	}
	return float32(s)
}

func insertTopK(top []CosineNeighbor, n CosineNeighbor, k int) []CosineNeighbor {
	if len(top) < k {
		top = append(top, n)
		for i := len(top) - 1; i > 0 && top[i].Score > top[i-1].Score; i-- {
			top[i], top[i-1] = top[i-1], top[i]
		}
		return top
	}
	if n.Score <= top[len(top)-1].Score {
		return top
	}
	top[len(top)-1] = n
	for i := len(top) - 1; i > 0 && top[i].Score > top[i-1].Score; i-- {
		top[i], top[i-1] = top[i-1], top[i]
	}
	return top
}
