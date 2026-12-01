package server

import (
	"context"

	"github.com/ollama/ollama/envconfig"
)

// runtimeBacklogPausesGgml reports whether the Python runtime queue should hold ggml loads.
func runtimeBacklogPausesGgml(ctx context.Context) bool {
	return runtimeBacklogPausesGgmlFrom(runtimeInferenceHealth(ctx))
}

func runtimeBacklogPausesGgmlFrom(h runtimeHealthSnapshot) bool {
	if !envconfig.GgmlPauseWhenRuntimeBusy() {
		return false
	}
	if !h.ok {
		return false
	}
	backlog := h.waiting + h.running
	return backlog >= envconfig.GgmlPauseRuntimeMinBacklog()
}

// trainingPausesGgml reports whether training currently blocks new ggml loads.
func (s *Server) trainingPausesGgml(ctx context.Context) bool {
	if s == nil || !envconfig.BlockInferenceDuringTraining() {
		return false
	}
	return s.trainingOccupiesGPU(ctx)
}

// trainingDeferPausesGgml reports whether waiting defer-* jobs should hold new ggml loads.
//
// WHY (T6c): idle-wait + continuous chat can starve promotion forever. Pause *new*
// loads only — in-flight generate keeps running until natural idle.
func (s *Server) trainingDeferPausesGgml() bool {
	if s == nil || !envconfig.TrainingDeferPausesGgml() || s.trainingDefer == nil {
		return false
	}
	st := s.trainingDefer.coordinationStats()
	n, _ := st["defer_waiting"].(int)
	return n > 0
}

func (s *Server) inferencePausesGgml(ctx context.Context, h runtimeHealthSnapshot) bool {
	return s.trainingPausesGgml(ctx) || s.trainingDeferPausesGgml() || runtimeBacklogPausesGgmlFrom(h)
}

// updateSchedInferencePauses pauses ggml scheduling when training or runtime backlog requires it.
func (s *Server) updateSchedInferencePauses(ctx context.Context) {
	s.updateSchedInferencePausesFromHealth(ctx, runtimeInferenceHealth(ctx))
}

func (s *Server) updateSchedInferencePausesFromHealth(ctx context.Context, h runtimeHealthSnapshot) {
	if s == nil || s.sched == nil {
		return
	}
	var reasons []string
	if s.trainingPausesGgml(ctx) {
		reasons = append(reasons, pauseReasonTrainingGPU)
	}
	if s.trainingDeferPausesGgml() {
		reasons = append(reasons, pauseReasonTrainingDefer)
	}
	if runtimeBacklogPausesGgmlFrom(h) {
		reasons = append(reasons, pauseReasonRuntimeBacklog)
	}
	s.sched.setPolicyPauseReasons(reasons)
}
