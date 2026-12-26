package neuronatlas

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/neuroncatalog"
)

const (
	FeedForwardFromKV     = "kv"
	FeedForwardFromTensor = "tensor"

	SkipAxisMismatch = "axis_mismatch"
	SkipNot2D        = "not_2d"
)

// Coverage flags what the index wrote.
type Coverage struct {
	Header         bool `json:"header"`
	DenseFFNDown   bool `json:"dense_ffn_down"`
	TokenEmbd      bool `json:"token_embd"`
	Vocab          bool `json:"vocab"`
}

// Fingerprint is the shape identity stored on the snapshot.
type Fingerprint struct {
	Architecture      string `json:"architecture"`
	BlockCount        int    `json:"block_count"`
	EmbeddingLength   int    `json:"embedding_length"`
	FeedForwardLength int    `json:"feed_forward_length"`
	FeedForwardFrom   string `json:"feed_forward_from,omitempty"`
}

// CatalogFP converts to the catalog fingerprint used for related/causal links.
func (f Fingerprint) CatalogFP() neuroncatalog.Fingerprint {
	return neuroncatalog.Fingerprint{
		Architecture: f.Architecture,
		BlockCount:   f.BlockCount,
		EmbeddingLen: f.EmbeddingLength,
		FeedForward:  f.FeedForwardLength,
	}
}

// TensorInfo is one named tensor in the blob.
type TensorInfo struct {
	Name  string   `json:"name"`
	Shape []uint64 `json:"shape"`
	Dtype string   `json:"dtype"`
	Kind  uint32   `json:"kind"`
}

// LayerSnapshot holds per-block tensor list and optional dense norms.
type LayerSnapshot struct {
	Tensors         []TensorInfo `json:"tensors"`
	FFNDownNorms    []float32    `json:"ffn_down_norms,omitempty"`
	FFNDownShape    []uint64     `json:"ffn_down_shape,omitempty"`
	FFNDownSkipped  string       `json:"ffn_down_skipped,omitempty"`
	ExpertTensors   []TensorInfo `json:"expert_tensors,omitempty"`
}

// TokenEmbdMeta records embedding tensor facts for later cosine.
type TokenEmbdMeta struct {
	Shape     []uint64 `json:"shape"`
	Kind      uint32   `json:"kind"`
	Dtype     string   `json:"dtype"`
	SizeBytes int64    `json:"size_bytes"`
	RowIsToken bool    `json:"row_is_token"`
}

// Snapshot is the digests-keyed weight index written by neurons index.
type Snapshot struct {
	Model       string                   `json:"model"`
	Digest      string                   `json:"digest"`
	Fingerprint Fingerprint              `json:"fingerprint"`
	Coverage    Coverage                 `json:"coverage"`
	Tensors     []TensorInfo             `json:"tensors"`
	Layers      map[string]LayerSnapshot `json:"layers"`
	Vocab       []string                 `json:"vocab,omitempty"`
	TokenEmbd   *TokenEmbdMeta           `json:"token_embd,omitempty"`
	GGUFPath    string                   `json:"gguf_path,omitempty"` // local path at index time; routes may re-resolve
}

// Dir returns $OLLAMA_MODELS/atlases.
func Dir() string {
	return filepath.Join(envconfig.Models(), "atlases")
}

// PathForDigest is the snapshot file for a weight digest.
func PathForDigest(digest string) string {
	stem := SanitizeDigestFile(digest)
	if stem == "" {
		return ""
	}
	return filepath.Join(Dir(), stem+".json")
}

// WriteFile writes snap under PathForDigest(snap.Digest).
func WriteFile(snap *Snapshot) (string, error) {
	if snap == nil {
		return "", fmt.Errorf("atlas: nil snapshot")
	}
	if strings.TrimSpace(snap.Digest) == "" {
		return "", fmt.Errorf("atlas: empty digest")
	}
	path := PathForDigest(snap.Digest)
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return "", err
	}
	b, err := json.Marshal(snap)
	if err != nil {
		return "", err
	}
	b = append(b, '\n')
	if err := os.WriteFile(path, b, 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// ReadFile loads a snapshot JSON document.
func ReadFile(path string) (*Snapshot, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var snap Snapshot
	if err := json.Unmarshal(b, &snap); err != nil {
		return nil, err
	}
	if snap.Layers == nil {
		snap.Layers = map[string]LayerSnapshot{}
	}
	return &snap, nil
}

// ReadForDigest loads the snapshot for digest, if present.
func ReadForDigest(digest string) (*Snapshot, error) {
	path := PathForDigest(digest)
	if path == "" {
		return nil, fmt.Errorf("atlas: empty digest")
	}
	return ReadFile(path)
}
