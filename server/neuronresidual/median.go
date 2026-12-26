package neuronresidual

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// PathForDigest returns $OLLAMA_MODELS/neuron-residuals/<digest>.json.
func PathForDigest(modelsDir, digest string) string {
	d := strings.TrimSpace(digest)
	if d == "" || strings.TrimSpace(modelsDir) == "" {
		return ""
	}
	safe := strings.ReplaceAll(d, "/", "_")
	return filepath.Join(modelsDir, "neuron-residuals", safe+".json")
}

// Document is the on-disk per-blob leaving-residual median table.
type Document struct {
	Digest  string             `json:"digest"`
	Prompt  string             `json:"prompt,omitempty"`
	Medians map[int]float32    `json:"-"`
	Layers  map[string]float32 `json:"layers"`
}

// DefaultCalibratePrompt is a fixed short text (≥2 tokens after tokenize).
const DefaultCalibratePrompt = "The quick brown fox jumps over the lazy dog."

// Load reads a median document. Missing file is a clear error for dose_unit residual.
func Load(path string) (*Document, error) {
	return LoadForDigest(path, "")
}

// LoadForDigest reads a median document and, when expectDigest is non-empty,
// refuses a file whose stored digest does not match the weight blob.
func LoadForDigest(path, expectDigest string) (*Document, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, fmt.Errorf("median file not found at %s", path)
		}
		return nil, err
	}
	var doc Document
	if err := json.Unmarshal(raw, &doc); err != nil {
		return nil, fmt.Errorf("median file %s: %w", path, err)
	}
	want := strings.TrimSpace(expectDigest)
	got := strings.TrimSpace(doc.Digest)
	if want != "" && got != "" && got != want {
		return nil, fmt.Errorf("median file digest %s does not match blob %s", got, want)
	}
	doc.Medians = make(map[int]float32, len(doc.Layers))
	for k, v := range doc.Layers {
		layer, err := strconv.Atoi(k)
		if err != nil {
			return nil, fmt.Errorf("median file %s: bad layer key %q", path, k)
		}
		doc.Medians[layer] = v
	}
	return &doc, nil
}

// Write stores medians keyed by layer index.
func Write(path, digest, prompt string, medians map[int]float32) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		return err
	}
	layers := make(map[string]float32, len(medians))
	for layer, v := range medians {
		layers[strconv.Itoa(layer)] = v
	}
	doc := Document{Digest: digest, Prompt: prompt, Layers: layers}
	raw, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(path, raw, 0o644)
}

// MedianL2FromRows computes the median L2 over rows of [n_embd, n_tokens]
// flattened column-major (token-major blocks of n_embd), skipping the first token.
func MedianL2FromRows(flat []float32, nEmbd, nTokens int) (float32, error) {
	if nEmbd <= 0 || nTokens < 2 {
		return 0, fmt.Errorf("need n_embd>0 and at least 2 tokens; got %d×%d", nEmbd, nTokens)
	}
	if len(flat) < nEmbd*nTokens {
		return 0, fmt.Errorf("flat len %d < %d", len(flat), nEmbd*nTokens)
	}
	vals := make([]float64, 0, nTokens-1)
	for t := 1; t < nTokens; t++ {
		sum := 0.0
		base := t * nEmbd
		for i := 0; i < nEmbd; i++ {
			v := float64(flat[base+i])
			sum += v * v
		}
		vals = append(vals, math.Sqrt(sum))
	}
	sort.Float64s(vals)
	mid := len(vals) / 2
	if len(vals)%2 == 0 {
		return float32((vals[mid-1] + vals[mid]) / 2), nil
	}
	return float32(vals[mid]), nil
}
