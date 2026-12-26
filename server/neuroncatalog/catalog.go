// Package neuroncatalog serves published MLP-neuron switch addresses and
// resolves options.neurons ids against a loaded GGUF fingerprint.
package neuroncatalog

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
)

// Fingerprint is the tensor shape identity of a loaded GGUF for id resolution.
type Fingerprint struct {
	Architecture string
	BlockCount   int
	EmbeddingLen int
	FeedForward  int
}

// Status values for measured catalog rows. Empty / "published" are seed rows.
const (
	StatusPublished = "published"
	StatusSwitch    = "switch"
	StatusMoves     = "moves"
	StatusBreaks    = "breaks"
)

// Record is one published or measured neuron row in the catalog.
type Record struct {
	Model          string  `json:"model"`
	Architecture   string  `json:"architecture"`
	BlockCount     int     `json:"block_count"`
	EmbeddingLen   int     `json:"embedding_length"`
	FeedForward    int     `json:"feed_forward_length"`
	Layer          int     `json:"layer"`
	Expert         *int    `json:"expert,omitempty"`
	N              int     `json:"n"`
	Sign           int     `json:"sign"` // +1 push up, -1 push down at peak
	Label          string  `json:"label"`
	PeakRaw        float32 `json:"peak_raw"`
	WrittenLength  float32 `json:"written_length,omitempty"`
	Status         string  `json:"status,omitempty"`
	SourceURL      string  `json:"source_url,omitempty"`
	Span           string  `json:"span,omitempty"`
	BlobDigest     string  `json:"blob_digest,omitempty"` // weight digest; required for atlas causal link
}

// ID returns L{layer}.N{n}, L{layer}.E{e}.N{n}, or L{layer}.S.N{n}.
func (r Record) ID() string {
	return api.FormatNeuronAddress(r.Layer, r.Expert, r.N)
}

// Resolvable reports whether id lookup may fill peak_raw from this row.
func (r Record) Resolvable() bool {
	switch strings.ToLower(strings.TrimSpace(r.Status)) {
	case "", StatusPublished, StatusSwitch:
		return true
	default:
		return false
	}
}

type fileSchema struct {
	Models []modelFile `json:"models"`
}

type modelFile struct {
	Name              string       `json:"name"`
	Architecture      string       `json:"architecture"`
	BlockCount        int          `json:"block_count"`
	EmbeddingLength   int          `json:"embedding_length"`
	FeedForwardLength int          `json:"feed_forward_length"`
	BlobDigest        string       `json:"blob_digest,omitempty"`
	Neurons           []neuronFile `json:"neurons"`
}

type neuronFile struct {
	Layer         int     `json:"layer"`
	Expert        *int    `json:"expert,omitempty"`
	N             int     `json:"n"`
	Sign          int     `json:"sign"`
	Label         string  `json:"label"`
	PeakRaw       float32 `json:"peak_raw"`
	WrittenLength float32 `json:"written_length,omitempty"`
	Status        string  `json:"status,omitempty"`
	SourceURL     string  `json:"source_url,omitempty"`
	Span          string  `json:"span,omitempty"`
	BlobDigest    string  `json:"blob_digest,omitempty"`
}

type cacheEntry struct {
	path  string
	mtime time.Time
	recs  []Record
}

var (
	mu           sync.Mutex
	seedRecs     []Record
	seedErr      error
	seedOnce     sync.Once
	envCache     cacheEntry
	modelCaches  = map[string]cacheEntry{} // path -> cached parse
)

func ensureSeed() {
	seedOnce.Do(func() {
		seedRecs, seedErr = parseCatalogJSON([]byte(seedJSON))
		for i := range seedRecs {
			if seedRecs[i].Status == "" {
				seedRecs[i].Status = StatusPublished
			}
		}
	})
}

// ResetForTest clears the cached catalog (tests only).
func ResetForTest() {
	mu.Lock()
	defer mu.Unlock()
	seedOnce = sync.Once{}
	seedRecs = nil
	seedErr = nil
	envCache = cacheEntry{}
	modelCaches = map[string]cacheEntry{}
}

// InvalidateOverlays drops mtime caches for env and per-model files so the next
// Load sees newly written catalogs without restarting the process.
func InvalidateOverlays() {
	mu.Lock()
	defer mu.Unlock()
	envCache = cacheEntry{}
	modelCaches = map[string]cacheEntry{}
}

func readOverlay(path string) ([]Record, error) {
	path = strings.TrimSpace(path)
	if path == "" {
		return nil, nil
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	mu.Lock()
	cached, ok := modelCaches[path]
	if ok && cached.mtime.Equal(st.ModTime()) {
		recs := cached.recs
		mu.Unlock()
		return recs, nil
	}
	mu.Unlock()

	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	recs, err := parseCatalogJSON(b)
	if err != nil {
		return nil, err
	}
	mu.Lock()
	modelCaches[path] = cacheEntry{path: path, mtime: st.ModTime(), recs: recs}
	mu.Unlock()
	return recs, nil
}

func envOverlay() ([]Record, error) {
	path := strings.TrimSpace(envconfig.NeuronCatalogPath())
	if path == "" {
		return nil, nil
	}
	st, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("ZEROLLAMA_NEURON_CATALOG: %w", err)
	}
	mu.Lock()
	if envCache.path == path && envCache.mtime.Equal(st.ModTime()) {
		recs := envCache.recs
		mu.Unlock()
		return recs, nil
	}
	mu.Unlock()
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("ZEROLLAMA_NEURON_CATALOG: %w", err)
	}
	recs, err := parseCatalogJSON(b)
	if err != nil {
		return nil, fmt.Errorf("ZEROLLAMA_NEURON_CATALOG: %w", err)
	}
	mu.Lock()
	envCache = cacheEntry{path: path, mtime: st.ModTime(), recs: recs}
	mu.Unlock()
	return recs, nil
}

// Load returns the seeded catalog plus the env overlay (mtime-aware).
func Load() ([]Record, error) {
	return LoadWithModelCatalog("")
}

// LoadWithModelCatalog merges seed, optional per-model measured file, then env overlay.
func LoadWithModelCatalog(modelCatalogPath string) ([]Record, error) {
	ensureSeed()
	if seedErr != nil {
		return nil, seedErr
	}
	out := append([]Record(nil), seedRecs...)
	if modelCatalogPath != "" {
		extra, err := readOverlay(modelCatalogPath)
		if err != nil {
			return nil, fmt.Errorf("neuron_catalog: %w", err)
		}
		out = mergeRecords(out, extra)
	}
	env, err := envOverlay()
	if err != nil {
		return nil, err
	}
	if len(env) > 0 {
		out = mergeRecords(out, env)
	}
	return out, nil
}

// ParseFile validates and returns records from a catalog JSON document.
func ParseFile(b []byte) ([]Record, error) {
	return parseCatalogJSON(b)
}

func parseCatalogJSON(b []byte) ([]Record, error) {
	var f fileSchema
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, err
	}
	out := make([]Record, 0)
	for _, m := range f.Models {
		if m.Name == "" || m.Architecture == "" {
			return nil, fmt.Errorf("catalog model missing name/architecture")
		}
		for _, n := range m.Neurons {
			sign := n.Sign
			if sign == 0 {
				if n.PeakRaw < 0 {
					sign = -1
				} else {
					sign = 1
				}
			}
			status := strings.TrimSpace(n.Status)
			digest := strings.TrimSpace(n.BlobDigest)
			if digest == "" {
				digest = strings.TrimSpace(m.BlobDigest)
			}
			out = append(out, Record{
				Model:         m.Name,
				Architecture:  m.Architecture,
				BlockCount:    m.BlockCount,
				EmbeddingLen:  m.EmbeddingLength,
				FeedForward:   m.FeedForwardLength,
				Layer:         n.Layer,
				Expert:        n.Expert,
				N:             n.N,
				Sign:          sign,
				Label:         n.Label,
				PeakRaw:       n.PeakRaw,
				WrittenLength: n.WrittenLength,
				Status:        status,
				SourceURL:     n.SourceURL,
				Span:          n.Span,
				BlobDigest:    digest,
			})
		}
	}
	return out, nil
}

func mergeRecords(base, extra []Record) []Record {
	type key struct {
		arch   string
		blocks int
		embd   int
		ff     int
		layer  int
		expert int // math.MinInt32 when Expert is nil
		n      int
	}
	fpKey := func(r Record) key {
		expertKey := math.MinInt32
		if r.Expert != nil {
			expertKey = *r.Expert
		}
		return key{r.Architecture, r.BlockCount, r.EmbeddingLen, r.FeedForward, r.Layer, expertKey, r.N}
	}
	idx := make(map[key]int, len(base))
	out := append([]Record(nil), base...)
	for i, r := range out {
		idx[fpKey(r)] = i
	}
	for _, r := range extra {
		k := fpKey(r)
		i, ok := idx[k]
		if !ok {
			idx[k] = len(out)
			out = append(out, r)
			continue
		}
		existing := out[i]
		// Measured switch overrides published / prior switch.
		if strings.EqualFold(r.Status, StatusSwitch) {
			out[i] = r
			continue
		}
		// moves/breaks never replace a resolvable peak.
		if existing.Resolvable() && !r.Resolvable() {
			continue
		}
		out[i] = r
	}
	return out
}

// Lookup returns the record for model + L{layer}.N{n}.
func Lookup(model, id string) (Record, bool, error) {
	return LookupWithModelCatalog(model, id, "")
}

// LookupWithModelCatalog is Lookup with an optional measured catalog path.
func LookupWithModelCatalog(model, id, modelCatalogPath string) (Record, bool, error) {
	recs, err := LoadWithModelCatalog(modelCatalogPath)
	if err != nil {
		return Record{}, false, err
	}
	layer, expert, n, err := api.ParseNeuronAddress(id)
	if err != nil {
		return Record{}, false, err
	}
	model = strings.TrimSpace(model)
	for _, r := range recs {
		if r.Model == model && r.Layer == layer && r.N == n && expertEqual(r.Expert, expert) {
			return r, true, nil
		}
	}
	return Record{}, false, nil
}

func expertEqual(a, b *int) bool {
	if a == nil && b == nil {
		return true
	}
	if a == nil || b == nil {
		return false
	}
	return *a == *b
}

// Search returns records whose label or id contains q (case-insensitive).
func Search(model, q string) ([]Record, error) {
	return SearchWithModelCatalog(model, q, "")
}

// SearchWithModelCatalog is Search with an optional measured catalog path.
func SearchWithModelCatalog(model, q, modelCatalogPath string) ([]Record, error) {
	recs, err := LoadWithModelCatalog(modelCatalogPath)
	if err != nil {
		return nil, err
	}
	q = strings.ToLower(strings.TrimSpace(q))
	model = strings.TrimSpace(model)
	var out []Record
	for _, r := range recs {
		if model != "" && r.Model != model {
			continue
		}
		if q == "" || strings.Contains(strings.ToLower(r.Label), q) || strings.Contains(strings.ToLower(r.ID()), q) {
			out = append(out, r)
		}
	}
	return out, nil
}

// Models lists distinct model names in the catalog.
func Models() ([]string, error) {
	return ModelsWithModelCatalog("")
}

// ModelsWithModelCatalog is Models with an optional measured catalog path.
func ModelsWithModelCatalog(modelCatalogPath string) ([]string, error) {
	recs, err := LoadWithModelCatalog(modelCatalogPath)
	if err != nil {
		return nil, err
	}
	seen := map[string]struct{}{}
	var out []string
	for _, r := range recs {
		if _, ok := seen[r.Model]; ok {
			continue
		}
		seen[r.Model] = struct{}{}
		out = append(out, r.Model)
	}
	return out, nil
}

// Resolve turns wire requests into pushes, applying catalog ids against fp.
func Resolve(reqs []api.NeuronPushRequest, fp Fingerprint) ([]api.NeuronPush, error) {
	return ResolveWithModelCatalog(reqs, fp, "")
}

// ResolveWithModelCatalog is Resolve with an optional measured catalog path.
func ResolveWithModelCatalog(reqs []api.NeuronPushRequest, fp Fingerprint, modelCatalogPath string) ([]api.NeuronPush, error) {
	if len(reqs) == 0 {
		return nil, nil
	}
	recs, err := LoadWithModelCatalog(modelCatalogPath)
	if err != nil {
		return nil, err
	}
	out := make([]api.NeuronPush, 0, len(reqs))
	for i, req := range reqs {
		p, err := resolveOne(req, fp, recs)
		if err != nil {
			return nil, fmt.Errorf("neurons[%d]: %w", i, err)
		}
		// Mul factor 0 (silence) is a real push. Add with a dose still needs
		// conversion; bare add raw 0 is a no-op.
		if p.Raw == 0 && !p.IsMul() && p.Dose == nil {
			continue
		}
		out = append(out, p)
	}
	if len(out) > api.MaxNeuronPushes {
		return nil, fmt.Errorf("neurons has %d entries; max is %d", len(out), api.MaxNeuronPushes)
	}
	return out, nil
}

func resolveOne(req api.NeuronPushRequest, fp Fingerprint, recs []Record) (api.NeuronPush, error) {
	mode := strings.TrimSpace(strings.ToLower(req.Mode))
	if mode == "" {
		mode = api.NeuronModeAdd
	}
	id := strings.TrimSpace(req.ID)
	if id != "" {
		layer, expert, n, err := api.ParseNeuronAddress(id)
		if err != nil {
			return api.NeuronPush{}, err
		}
		rec, ok := findMatchingRecord(recs, fp, layer, expert, n)
		if !ok {
			return api.NeuronPush{}, fmt.Errorf("id %s does not match loaded model (arch=%s blocks=%d embd=%d ff=%d)",
				id, fp.Architecture, fp.BlockCount, fp.EmbeddingLen, fp.FeedForward)
		}
		if err := boundsCheck(fp, layer, n); err != nil {
			return api.NeuronPush{}, err
		}
		p := api.NeuronPush{
			Layer:    layer,
			Expert:   expert,
			N:        n,
			Mode:     mode,
			Dose:     req.Dose,
			DoseUnit: req.DoseUnit,
			ID:       id,
			Label:    rec.Label,
		}
		switch {
		case mode == api.NeuronModeMul:
			if req.Dose == nil {
				return api.NeuronPush{}, fmt.Errorf("mode mul requires dose")
			}
			p.Raw = *req.Dose
		case req.Dose != nil:
			// Dose replaces peak_raw; convert to raw in applyNeuronOptions.
			p.Raw = 0
		case req.Raw != nil:
			p.Raw = *req.Raw
		default:
			p.Raw = rec.PeakRaw
		}
		return p, nil
	}

	if req.Layer == nil || req.N == nil {
		return api.NeuronPush{}, fmt.Errorf("layer and n are required when id is omitted")
	}
	if req.Raw == nil && req.Dose == nil {
		return api.NeuronPush{}, fmt.Errorf("raw or dose is required when id is omitted")
	}
	if err := boundsCheck(fp, *req.Layer, *req.N); err != nil {
		return api.NeuronPush{}, err
	}
	p := api.NeuronPush{
		Layer:    *req.Layer,
		Expert:   req.Expert,
		N:        *req.N,
		Mode:     mode,
		Dose:     req.Dose,
		DoseUnit: req.DoseUnit,
	}
	if mode == api.NeuronModeMul {
		p.Raw = *req.Dose
	} else if req.Raw != nil {
		p.Raw = *req.Raw
	}
	// Add + dose only: Raw stays 0 until dose conversion.
	if rec, ok := findMatchingRecord(recs, fp, p.Layer, p.Expert, p.N); ok {
		p.Label = rec.Label
		p.ID = rec.ID()
	} else {
		p.ID = api.FormatNeuronAddress(p.Layer, p.Expert, p.N)
	}
	return p, nil
}

func findMatchingRecord(recs []Record, fp Fingerprint, layer int, expert *int, n int) (Record, bool) {
	var published Record
	var havePublished bool
	for _, r := range recs {
		if r.Layer != layer || r.N != n || !expertEqual(r.Expert, expert) {
			continue
		}
		if r.Architecture != fp.Architecture {
			continue
		}
		if r.BlockCount != fp.BlockCount || r.EmbeddingLen != fp.EmbeddingLen || r.FeedForward != fp.FeedForward {
			continue
		}
		if !r.Resolvable() {
			continue
		}
		if strings.EqualFold(r.Status, StatusSwitch) {
			return r, true
		}
		published = r
		havePublished = true
	}
	return published, havePublished
}

func boundsCheck(fp Fingerprint, layer, n int) error {
	if layer < 0 || layer >= fp.BlockCount {
		return fmt.Errorf("layer %d out of range [0,%d)", layer, fp.BlockCount)
	}
	if n < 0 || n >= fp.FeedForward {
		return fmt.Errorf("n %d out of range [0,%d)", n, fp.FeedForward)
	}
	return nil
}

// WriteFile writes a catalog JSON document for one model fingerprint.
// Blob digest is taken from the first non-empty Record.BlobDigest.
func WriteFile(path string, modelName string, fp Fingerprint, neurons []Record) error {
	blobDigest := ""
	nf := make([]neuronFile, 0, len(neurons))
	for _, n := range neurons {
		if blobDigest == "" {
			blobDigest = strings.TrimSpace(n.BlobDigest)
		}
		nf = append(nf, neuronFile{
			Layer:         n.Layer,
			Expert:        n.Expert,
			N:             n.N,
			Sign:          n.Sign,
			Label:         n.Label,
			PeakRaw:       n.PeakRaw,
			WrittenLength: n.WrittenLength,
			Status:        n.Status,
			SourceURL:     n.SourceURL,
			Span:          n.Span,
			BlobDigest:    strings.TrimSpace(n.BlobDigest),
		})
	}
	doc := fileSchema{Models: []modelFile{{
		Name:              modelName,
		Architecture:      fp.Architecture,
		BlockCount:        fp.BlockCount,
		EmbeddingLength:   fp.EmbeddingLen,
		FeedForwardLength: fp.FeedForward,
		BlobDigest:        blobDigest,
		Neurons:           nf,
	}}}
	b, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	b = append(b, '\n')
	return os.WriteFile(path, b, 0o644)
}

// MatchingSeedAddresses returns seed records whose fingerprint matches fp.
func MatchingSeedAddresses(fp Fingerprint) ([]Record, error) {
	ensureSeed()
	if seedErr != nil {
		return nil, seedErr
	}
	var out []Record
	for _, r := range seedRecs {
		if r.Architecture == fp.Architecture &&
			r.BlockCount == fp.BlockCount &&
			r.EmbeddingLen == fp.EmbeddingLen &&
			r.FeedForward == fp.FeedForward {
			out = append(out, r)
		}
	}
	return out, nil
}
