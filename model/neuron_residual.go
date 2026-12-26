package model

import (
	"sync"

	"github.com/ollama/ollama/ml"
)

// NeuronResidualCapturer is implemented by Go-engine models that can sample
// leaving-residual L2 medians for dose_unit residual calibration.
type NeuronResidualCapturer interface {
	SupportsNeuronResidualCapture() bool
	SetNeuronResidualCapture(active bool) error
	ClearNeuronResidualCapture()
	NeuronResidualTensors() map[int]ml.Tensor
}

// NeuronResidualState collects per-layer hidden tensors during one forward.
type NeuronResidualState struct {
	mu      sync.Mutex
	active  bool
	tensors map[int]ml.Tensor
}

// SetActive arms or disarms capture for the next Forward.
func (s *NeuronResidualState) SetActive(active bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.active = active
	if !active {
		s.tensors = nil
	}
}

// Active reports whether capture is armed.
func (s *NeuronResidualState) Active() bool {
	if s == nil {
		return false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.active
}

// Clear drops the plan and tensors.
func (s *NeuronResidualState) Clear() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.active = false
	s.tensors = nil
}

// Record keeps a graph tensor for one layer. Callers pass the leaving residual
// stream (Gemma 3n: the active altup slice of shape [n_embd, n_tokens, 1]).
func (s *NeuronResidualState) Record(ctx ml.Context, layer int, hidden ml.Tensor) {
	if s == nil || hidden == nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.active {
		return
	}
	if s.tensors == nil {
		s.tensors = make(map[int]ml.Tensor)
	}
	s.tensors[layer] = hidden
}

// Tensors returns the captured layer → tensor map (may be empty).
func (s *NeuronResidualState) Tensors() map[int]ml.Tensor {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.tensors) == 0 {
		return nil
	}
	out := make(map[int]ml.Tensor, len(s.tensors))
	for k, v := range s.tensors {
		out[k] = v
	}
	return out
}
