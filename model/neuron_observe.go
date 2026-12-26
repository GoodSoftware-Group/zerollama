package model

import (
	"fmt"
	"strconv"
	"strings"
	"sync"

	"github.com/ollama/ollama/ml"
)

const (
	// ObserveMaxRows is the maximum post-gate rows copied per step.
	ObserveMaxRows = 8
	// ObserveMaxCopyBytes drops observation when 8*ff*4 exceeds this.
	ObserveMaxCopyBytes = 1 << 20
	// ObserveWarmingRows is the count before status becomes observed.
	ObserveWarmingRows = 64
	// ObserveHostBudget is the host-update budget; slower drops the next sample.
	ObserveHostBudget = 2e6 // nanoseconds ≈ 2ms
	// ObserveHistBins is the signed log-magnitude histogram width.
	ObserveHistBins = 8
	// DiscoverStdRatio is the minimum std / layer-median-std for an outlier.
	DiscoverStdRatio = 4.0
	// DiscoverMeanFraction is the duty-cycle cut: |mean| must be < fraction * std.
	DiscoverMeanFraction = 0.5
	// DiscoverMaxOutliers caps returned rows per layer and phase.
	DiscoverMaxOutliers = 16
)

// ObservePhase separates prefill and decode populations.
type ObservePhase string

const (
	ObservePrefill ObservePhase = "prefill"
	ObserveDecode  ObservePhase = "decode"
)

// ObservePolicy parses ZEROLLAMA_NEURON_OBSERVE.
type ObservePolicy struct {
	Enabled bool
	// Layers is nil when rotating through every layer; otherwise the allowlist.
	Layers []int
}

// ParseObservePolicy parses the env string. Empty / 0 / off → disabled.
// 1 / on / true / all → rotate all layers. Comma list → those layers only.
func ParseObservePolicy(raw string) ObservePolicy {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return ObservePolicy{}
	}
	low := strings.ToLower(raw)
	switch low {
	case "0", "off", "false", "no":
		return ObservePolicy{}
	case "1", "on", "true", "yes", "all":
		return ObservePolicy{Enabled: true}
	}
	var layers []int
	for _, part := range strings.Split(raw, ",") {
		part = strings.TrimSpace(part)
		if part == "" {
			continue
		}
		part = strings.TrimPrefix(strings.ToLower(part), "l")
		n, err := strconv.Atoi(part)
		if err != nil || n < 0 {
			continue
		}
		layers = append(layers, n)
	}
	if len(layers) == 0 {
		return ObservePolicy{}
	}
	return ObservePolicy{Enabled: true, Layers: layers}
}

// ObservePlan is one forward's sampling decision, set by the runner.
type ObservePlan struct {
	Layer        int
	RowIndices   []int32
	FeedForward  int
	Phase        ObservePhase
	NumLayers    int
}

// NeuronObserveState holds the active plan and the sampled row tensor for one forward.
type NeuronObserveState struct {
	mu     sync.Mutex
	plan   *ObservePlan
	sample ml.Tensor
}

// NeuronObserver is implemented by dense models that can sample post-gate rows.
type NeuronObserver interface {
	SupportsNeuronObserve() bool
	SetNeuronObserve(plan *ObservePlan) error
	ClearNeuronObserve()
	NeuronObserveSample() ml.Tensor
}

// Set installs a plan for the next Forward. nil clears.
func (s *NeuronObserveState) Set(plan *ObservePlan) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.plan = plan
	s.sample = nil
}

// Clear drops the plan and sample.
func (s *NeuronObserveState) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.plan = nil
	s.sample = nil
}

// Active reports whether a plan is installed.
func (s *NeuronObserveState) Active() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.plan != nil
}

// Wants reports whether this layer should sample.
func (s *NeuronObserveState) Wants(layer int) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.plan != nil && s.plan.Layer == layer && len(s.plan.RowIndices) > 0
}

// Capture gathers planned rows from postGate into the sample tensor.
// postGate layout: ne[0]=channels, ne[1]=tokens.
func (s *NeuronObserveState) Capture(ctx ml.Context, layer int, postGate ml.Tensor) {
	if s == nil || postGate == nil || ctx == nil {
		return
	}
	s.mu.Lock()
	plan := s.plan
	s.mu.Unlock()
	if plan == nil || plan.Layer != layer || len(plan.RowIndices) == 0 {
		return
	}
	nTok := postGate.Dim(1)
	if nTok <= 0 {
		nTok = 1
	}
	nChan := postGate.Dim(0)
	if plan.FeedForward > 0 && nChan != plan.FeedForward {
		return
	}
	idxs := make([]int32, 0, len(plan.RowIndices))
	for _, i := range plan.RowIndices {
		if i >= 0 && int(i) < nTok {
			idxs = append(idxs, i)
		}
	}
	if len(idxs) == 0 {
		return
	}
	idxT := ctx.Input().FromInts(idxs, len(idxs))
	sample := postGate.Rows(ctx, idxT)
	s.mu.Lock()
	s.sample = sample
	s.mu.Unlock()
}

// Sample returns the captured row tensor, if any.
func (s *NeuronObserveState) Sample() ml.Tensor {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.sample
}

// TakeSample returns and clears the sample tensor.
func (s *NeuronObserveState) TakeSample() ml.Tensor {
	s.mu.Lock()
	defer s.mu.Unlock()
	t := s.sample
	s.sample = nil
	return t
}

// CopyBudgetOK reports whether 8*ff*4 fits under ObserveMaxCopyBytes.
func CopyBudgetOK(feedForward int) bool {
	if feedForward <= 0 {
		return false
	}
	return ObserveMaxRows*feedForward*4 <= ObserveMaxCopyBytes
}

// PrefillRowIndices spreads up to ObserveMaxRows indices across nTokens.
func PrefillRowIndices(nTokens int) []int32 {
	if nTokens <= 0 {
		return nil
	}
	k := ObserveMaxRows
	if nTokens < k {
		k = nTokens
	}
	out := make([]int32, k)
	if k == 1 {
		out[0] = int32(nTokens - 1)
		return out
	}
	for i := 0; i < k; i++ {
		out[i] = int32(i * (nTokens - 1) / (k - 1))
	}
	return out
}

// DecodeRowIndices returns the last token index.
func DecodeRowIndices(nTokens int) []int32 {
	if nTokens <= 0 {
		return nil
	}
	return []int32{int32(nTokens - 1)}
}

// NextRotateLayer advances the cursor through layers (or the allowlist).
func NextRotateLayer(cursor *uint64, numLayers int, allow []int) (int, error) {
	if numLayers <= 0 {
		return 0, fmt.Errorf("observe: no layers")
	}
	var c uint64
	if cursor != nil {
		c = *cursor
		*cursor = c + 1
	}
	if len(allow) == 0 {
		return int(c % uint64(numLayers)), nil
	}
	filtered := make([]int, 0, len(allow))
	for _, l := range allow {
		if l >= 0 && l < numLayers {
			filtered = append(filtered, l)
		}
	}
	if len(filtered) == 0 {
		return 0, fmt.Errorf("observe: no allowed layers in range")
	}
	return filtered[int(c%uint64(len(filtered)))], nil
}
