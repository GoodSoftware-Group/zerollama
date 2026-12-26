package model

import (
	"fmt"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/model/input"
)

// NeuronSteerer is implemented by models that accept residual neuron pushes.
type NeuronSteerer interface {
	SupportsNeuronSteer() bool
	SetNeuronSteer(bySeq map[int][]api.NeuronPush) error
	ClearNeuronSteer()
}

// NeuronMoEHitter reports MoE expert selection counts for map honesty.
type NeuronMoEHitter interface {
	NeuronExpertHits() map[int]int
	NeuronMoESelectedSample() (layer int, selected ml.Tensor)
	NeuronMoEPushedExperts(layer int) map[int]struct{}
	NeuronMoEAddHits(layer, n int)
}

// NeuronSteerState holds per-forward residual adds keyed by layer.
// bySeq maps cache sequence id -> pushes for that sequence.
type NeuronSteerState struct {
	mu    sync.Mutex
	bySeq map[int][]api.NeuronPush
	// columns caches ffn_down[:, n] as F32 of length n_embd
	columns map[columnKey][]float32
	// expertHits accumulates selection counts per layer for MoE map honesty.
	expertHits map[int]int
	// selectedSample is the TopK indices tensor for the first layer with a routed push.
	selectedSample ml.Tensor
	selectedLayer  int
	pushedExperts  map[int]map[int]struct{} // layer -> expert set (shared uses ExpertShared)
}

type columnKey struct {
	layer  int
	expert int // denseExpertUnset for dense columns
	n      int
}

const denseExpertUnset = int(^uint(0) >> 1)

func (s *NeuronSteerState) Set(bySeq map[int][]api.NeuronPush) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.expertHits = nil
	s.selectedSample = nil
	s.selectedLayer = -1
	s.pushedExperts = nil
	if len(bySeq) == 0 {
		s.bySeq = nil
		return
	}
	s.bySeq = bySeq
	s.pushedExperts = map[int]map[int]struct{}{}
	for _, pushes := range bySeq {
		for _, p := range pushes {
			if p.Expert == nil {
				continue
			}
			if !p.IsMul() && p.Raw == 0 {
				continue
			}
			set := s.pushedExperts[p.Layer]
			if set == nil {
				set = map[int]struct{}{}
				s.pushedExperts[p.Layer] = set
			}
			set[*p.Expert] = struct{}{}
		}
	}
}

func (s *NeuronSteerState) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.bySeq = nil
	s.expertHits = nil
	s.selectedSample = nil
	s.selectedLayer = -1
	s.pushedExperts = nil
}

// ExpertHits returns a copy of layer → selection counts for pushed experts.
func (s *NeuronSteerState) ExpertHits() map[int]int {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.expertHits) == 0 {
		return nil
	}
	out := make(map[int]int, len(s.expertHits))
	for k, v := range s.expertHits {
		out[k] = v
	}
	return out
}

// WatchSelected keeps the TopK indices tensor for one pushed MoE layer.
func (s *NeuronSteerState) WatchSelected(layer int, selected ml.Tensor) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if selected == nil || s.pushedExperts == nil {
		return
	}
	set := s.pushedExperts[layer]
	if len(set) == 0 {
		return
	}
	// Shared-only pushes do not need TopK.
	routed := false
	for e := range set {
		if e != api.ExpertShared {
			routed = true
			break
		}
	}
	if !routed {
		return
	}
	if s.selectedSample != nil {
		return
	}
	s.selectedSample = selected
	s.selectedLayer = layer
}

// TakeSelectedSample returns and clears the watched TopK tensor.
func (s *NeuronSteerState) TakeSelectedSample() (layer int, selected ml.Tensor) {
	s.mu.Lock()
	defer s.mu.Unlock()
	layer = s.selectedLayer
	selected = s.selectedSample
	s.selectedSample = nil
	s.selectedLayer = -1
	return layer, selected
}

// AddExpertHits increments the hit count for a layer.
func (s *NeuronSteerState) AddExpertHits(layer, n int) {
	if n <= 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.expertHits == nil {
		s.expertHits = map[int]int{}
	}
	s.expertHits[layer] += n
}

// PushedExpertsFor returns the expert ids pushed on a layer.
func (s *NeuronSteerState) PushedExpertsFor(layer int) map[int]struct{} {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.pushedExperts == nil {
		return nil
	}
	src := s.pushedExperts[layer]
	if len(src) == 0 {
		return nil
	}
	out := make(map[int]struct{}, len(src))
	for e := range src {
		out[e] = struct{}{}
	}
	return out
}

func (s *NeuronSteerState) Active() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.bySeq) > 0
}

// ColumnCacheGet returns a cached dense column or nil.
func (s *NeuronSteerState) ColumnCacheGet(layer, n int) []float32 {
	return s.columnCacheGet(layer, denseExpertUnset, n)
}

// ColumnCachePut stores a dense column for the life of the load.
func (s *NeuronSteerState) ColumnCachePut(layer, n int, col []float32) {
	s.columnCachePut(layer, denseExpertUnset, n, col)
}

// ExpertColumnCacheGet returns a cached expert column or nil.
func (s *NeuronSteerState) ExpertColumnCacheGet(layer, expert, n int) []float32 {
	return s.columnCacheGet(layer, expert, n)
}

// ExpertColumnCachePut stores an expert column for the life of the load.
func (s *NeuronSteerState) ExpertColumnCachePut(layer, expert, n int, col []float32) {
	s.columnCachePut(layer, expert, n, col)
}

func (s *NeuronSteerState) columnCacheGet(layer, expert, n int) []float32 {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.columns == nil {
		return nil
	}
	return s.columns[columnKey{layer, expert, n}]
}

func (s *NeuronSteerState) columnCachePut(layer, expert, n int, col []float32) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.columns == nil {
		s.columns = make(map[columnKey][]float32)
	}
	s.columns[columnKey{layer, expert, n}] = col
}

// Apply adds the steered residual for one layer onto hidden (shape [n_embd, n_tokens]).
// gather(layer, n) must return the ffn_down column for neuron n.
func (s *NeuronSteerState) Apply(ctx ml.Context, layer int, hidden ml.Tensor, batch input.Batch, gather func(layer, n int) ([]float32, error)) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || hidden == nil {
		return hidden, nil
	}
	nTokens := hidden.Dim(1)
	if nTokens == 0 {
		nTokens = 1
	}
	nEmbd := hidden.Dim(0)
	if nEmbd <= 0 {
		return hidden, nil
	}

	// Per-sequence summed vectors for this layer.
	seqVec := map[int][]float32{}
	for seqID, pushes := range bySeq {
		var sum []float32
		for _, p := range pushes {
			if p.Layer != layer || p.IsMul() || p.Raw == 0 || p.Expert != nil {
				continue
			}
			col, err := gather(layer, p.N)
			if err != nil {
				return nil, err
			}
			if len(col) != nEmbd {
				return nil, fmt.Errorf("neuron steer: column len %d != n_embd %d", len(col), nEmbd)
			}
			if sum == nil {
				sum = make([]float32, nEmbd)
			}
			for i := range sum {
				sum[i] += p.Raw * col[i]
			}
		}
		if sum != nil {
			seqVec[seqID] = sum
		}
	}
	if len(seqVec) == 0 {
		return hidden, nil
	}

	tokenSeqs, err := sequenceIDsForHidden(batch, nTokens)
	if err != nil {
		return nil, err
	}

	// Uniform: every token wants the same vector.
	if nTokens > 0 {
		first := seqVec[tokenSeqs[0]]
		uniform := first != nil
		for i := 1; i < nTokens && uniform; i++ {
			v := seqVec[tokenSeqs[i]]
			if sameFloat32(v, first) {
				continue
			}
			uniform = false
		}
		if uniform && first != nil {
			add := ctx.Input().FromFloats(first, nEmbd)
			return hidden.Add(ctx, add), nil
		}
	}

	// Mixed: [n_embd, n_tokens] with ne[0]=n_embd fastest.
	flat := make([]float32, nEmbd*nTokens)
	for t := 0; t < nTokens; t++ {
		v := seqVec[tokenSeqs[t]]
		if v == nil {
			continue
		}
		copy(flat[t*nEmbd:(t+1)*nEmbd], v)
	}
	add := ctx.Input().FromFloats(flat, nEmbd, nTokens)
	return hidden.Add(ctx, add), nil
}

// ApplyMul scales dense pre-down activations ([n_ff, n_tokens] or with a size-1
// trailing axis) by mode=mul factors. Channels without a mul stay at 1.
func (s *NeuronSteerState) ApplyMul(ctx ml.Context, layer int, act ml.Tensor, batch input.Batch) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || act == nil {
		return act, nil
	}
	nFF := act.Dim(0)
	nTokens := act.Dim(1)
	if nFF <= 0 {
		return act, nil
	}
	if nTokens <= 0 {
		nTokens = 1
	}

	seqFac := map[int][]float32{}
	for seqID, pushes := range bySeq {
		var fac []float32
		for _, p := range pushes {
			if p.Layer != layer || !p.IsMul() || p.Expert != nil {
				continue
			}
			if p.N < 0 || p.N >= nFF {
				return nil, fmt.Errorf("neuron mul: n %d out of range [0,%d)", p.N, nFF)
			}
			if fac == nil {
				fac = onesFloat32(nFF)
			}
			fac[p.N] *= p.Raw
		}
		if fac != nil {
			seqFac[seqID] = fac
		}
	}
	if len(seqFac) == 0 {
		return act, nil
	}

	tokenSeqs, err := sequenceIDsForHidden(batch, nTokens)
	if err != nil {
		return nil, err
	}

	if nTokens > 0 {
		first := seqFac[tokenSeqs[0]]
		uniform := first != nil
		for i := 1; i < nTokens && uniform; i++ {
			if !sameFloat32(seqFac[tokenSeqs[i]], first) {
				uniform = false
			}
		}
		if uniform && first != nil {
			scale := ctx.Input().FromFloats(first, nFF)
			return act.Mul(ctx, scale), nil
		}
	}

	flat := make([]float32, nFF*nTokens)
	for t := 0; t < nTokens; t++ {
		fac := seqFac[tokenSeqs[t]]
		if fac == nil {
			for i := 0; i < nFF; i++ {
				flat[t*nFF+i] = 1
			}
			continue
		}
		copy(flat[t*nFF:(t+1)*nFF], fac)
	}
	scale := ctx.Input().FromFloats(flat, nFF, nTokens)
	return act.Mul(ctx, scale), nil
}

// sharedBatchPushes returns one sequence's push list for MoE tables that are
// shared across the batch. Same-hash batches carry the same effect; folding
// every sequence would multiply scales or sum residuals once per copy.
func sharedBatchPushes(bySeq map[int][]api.NeuronPush) []api.NeuronPush {
	for _, pushes := range bySeq {
		return pushes
	}
	return nil
}

// ApplyMulMoE scales routed pre-down activations ([n_ff, n_expert_used, n_tokens])
// for mode=mul expert addresses. Only the selected expert slot is scaled.
func (s *NeuronSteerState) ApplyMulMoE(
	ctx ml.Context,
	layer int,
	act ml.Tensor,
	selectedExperts ml.Tensor,
	numExperts int,
) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || act == nil || numExperts <= 0 || selectedExperts == nil {
		return act, nil
	}
	nFF := act.Dim(0)
	if nFF <= 0 {
		return act, nil
	}
	table := onesFloat32(nFF * numExperts)
	have := false
	for _, p := range sharedBatchPushes(bySeq) {
		if p.Layer != layer || !p.IsMul() || p.Expert == nil {
			continue
		}
		e := *p.Expert
		if e < 0 || e >= numExperts {
			continue
		}
		if p.N < 0 || p.N >= nFF {
			return nil, fmt.Errorf("neuron mul: n %d out of range [0,%d)", p.N, nFF)
		}
		table[e*nFF+p.N] *= p.Raw
		have = true
	}
	if !have {
		return act, nil
	}
	nTokens := act.Dim(2)
	if nTokens <= 0 {
		nTokens = 1
	}
	tab := ctx.Input().FromFloats(table, nFF, numExperts)
	if nTokens > 1 {
		tab = tab.Reshape(ctx, nFF, numExperts, 1).Repeat(ctx, 2, nTokens)
	} else {
		tab = tab.Reshape(ctx, nFF, numExperts, 1)
	}
	scale := tab.Rows(ctx, selectedExperts)
	return act.Mul(ctx, scale), nil
}

// ApplyMulShared scales the shared-expert pre-down activation for ExpertShared muls.
func (s *NeuronSteerState) ApplyMulShared(ctx ml.Context, layer int, act ml.Tensor) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || act == nil {
		return act, nil
	}
	nFF := act.Dim(0)
	if nFF <= 0 {
		return act, nil
	}
	fac := onesFloat32(nFF)
	have := false
	for _, p := range sharedBatchPushes(bySeq) {
		if p.Layer != layer || !p.IsMul() || p.Expert == nil || *p.Expert != api.ExpertShared {
			continue
		}
		if p.N < 0 || p.N >= nFF {
			return nil, fmt.Errorf("neuron mul: n %d out of range [0,%d)", p.N, nFF)
		}
		fac[p.N] *= p.Raw
		have = true
	}
	if !have {
		return act, nil
	}
	scale := ctx.Input().FromFloats(fac, nFF)
	return act.Mul(ctx, scale), nil
}

func onesFloat32(n int) []float32 {
	out := make([]float32, n)
	for i := range out {
		out[i] = 1
	}
	return out
}

// ApplyMoE builds residual for routed experts on one layer and adds it onto
// experts ([n_embd, n_expert_used, n_tokens]). When routingWeights is non-nil,
// the residual is routing_weight * column (DeepSeek / Qwen / Gemma 4). When it
// is nil, the residual is raw * column (Llama 4: the sigmoid already scaled the
// expert input). gather(layer, expert, n) returns the ffn_down_exps column.
// Shared-expert pushes (ExpertShared) are ignored here.
func (s *NeuronSteerState) ApplyMoE(
	ctx ml.Context,
	layer int,
	experts ml.Tensor,
	selectedExperts ml.Tensor,
	routingWeights ml.Tensor,
	numExperts int,
	gather func(layer, expert, n int) ([]float32, error),
) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || experts == nil || numExperts <= 0 {
		return experts, nil
	}
	nEmbd := experts.Dim(0)
	if nEmbd <= 0 {
		return experts, nil
	}

	// One shared residual table for the batch. Same-hash sequences share one effect.
	table := make([]float32, nEmbd*numExperts)
	have := false
	for _, p := range sharedBatchPushes(bySeq) {
		if p.Layer != layer || p.IsMul() || p.Raw == 0 || p.Expert == nil {
			continue
		}
		e := *p.Expert
		if e < 0 || e >= numExperts {
			continue
		}
		col, err := gather(layer, e, p.N)
		if err != nil {
			return nil, err
		}
		if len(col) != nEmbd {
			return nil, fmt.Errorf("neuron moe steer: column len %d != n_embd %d", len(col), nEmbd)
		}
		base := e * nEmbd
		for i := range col {
			table[base+i] += p.Raw * col[i]
		}
		have = true
	}
	if !have {
		return experts, nil
	}

	nTokens := experts.Dim(2)
	if nTokens <= 0 {
		nTokens = 1
	}
	// [n_embd, n_expert] -> repeat across tokens -> [n_embd, n_expert, n_tokens]
	tab := ctx.Input().FromFloats(table, nEmbd, numExperts)
	if nTokens > 1 {
		tab = tab.Reshape(ctx, nEmbd, numExperts, 1).Repeat(ctx, 2, nTokens)
	} else {
		tab = tab.Reshape(ctx, nEmbd, numExperts, 1)
	}
	gathered := tab.Rows(ctx, selectedExperts)
	if routingWeights != nil {
		gathered = gathered.Mul(ctx, routingWeights)
	}
	return experts.Add(ctx, gathered), nil
}

// ApplyMoEShared adds the shared-expert residual (ExpertShared) onto sharedOut,
// multiplied by the same gate tensor already applied to the shared MLP output.
// gate may be nil when the model has no SharedGateInp.
func (s *NeuronSteerState) ApplyMoEShared(
	ctx ml.Context,
	layer int,
	sharedOut ml.Tensor,
	gate ml.Tensor,
	gather func(layer, n int) ([]float32, error),
) (ml.Tensor, error) {
	s.mu.Lock()
	bySeq := s.bySeq
	s.mu.Unlock()
	if len(bySeq) == 0 || sharedOut == nil {
		return sharedOut, nil
	}
	nEmbd := sharedOut.Dim(0)
	if nEmbd <= 0 {
		return sharedOut, nil
	}
	sum := make([]float32, nEmbd)
	have := false
	for _, p := range sharedBatchPushes(bySeq) {
		if p.Layer != layer || p.IsMul() || p.Raw == 0 || p.Expert == nil || *p.Expert != api.ExpertShared {
			continue
		}
		col, err := gather(layer, p.N)
		if err != nil {
			return nil, err
		}
		if len(col) != nEmbd {
			return nil, fmt.Errorf("neuron shared steer: column len %d != n_embd %d", len(col), nEmbd)
		}
		for i := range sum {
			sum[i] += p.Raw * col[i]
		}
		have = true
	}
	if !have {
		return sharedOut, nil
	}
	nTokens := sharedOut.Dim(1)
	if nTokens <= 0 {
		nTokens = 1
	}
	// Shared expert runs on every token.
	s.AddExpertHits(layer, nTokens)
	var add ml.Tensor
	if nTokens == 1 {
		add = ctx.Input().FromFloats(sum, nEmbd)
	} else {
		flat := make([]float32, nEmbd*nTokens)
		for t := 0; t < nTokens; t++ {
			copy(flat[t*nEmbd:(t+1)*nEmbd], sum)
		}
		add = ctx.Input().FromFloats(flat, nEmbd, nTokens)
	}
	if gate != nil {
		add = add.Mul(ctx, gate)
	}
	return sharedOut.Add(ctx, add), nil
}

func sameFloat32(a, b []float32) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// sequenceIDsForHidden maps each column of the current hidden state to a
// cache sequence id. After the last layer slices to Outputs, hidden.Dim(1)
// is len(OutputIndices), not len(Sequences).
func sequenceIDsForHidden(batch input.Batch, nTokens int) ([]int, error) {
	if nTokens <= 0 {
		return nil, fmt.Errorf("neuron steer: empty hidden")
	}
	if len(batch.Sequences) == nTokens {
		out := make([]int, nTokens)
		copy(out, batch.Sequences)
		return out, nil
	}
	if len(batch.OutputIndices) == nTokens {
		out := make([]int, nTokens)
		for t, idx := range batch.OutputIndices {
			if int(idx) < 0 || int(idx) >= len(batch.Sequences) {
				return nil, fmt.Errorf("neuron steer: output index %d out of range for %d sequences", idx, len(batch.Sequences))
			}
			out[t] = batch.Sequences[idx]
		}
		return out, nil
	}
	return nil, fmt.Errorf("neuron steer: hidden tokens %d do not match sequences %d or output indices %d",
		nTokens, len(batch.Sequences), len(batch.OutputIndices))
}
