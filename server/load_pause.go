package server

import (
	"fmt"
	"log/slog"
	"sort"
	"strings"
)

// Load-pause labels. One bool still gates GetRunner; the set says who latched it.
// WHY names instead of one "training_or_runtime_backlog" string: music, video, a
// deferred train job, and a runtime queue all pause chat loads, and the old label
// blamed training for every one of them.
const (
	pauseReasonGgmlEviction   = "ggml_eviction"
	pauseReasonTrainingGPU    = "training_gpu"
	pauseReasonTrainingDefer  = "training_defer"
	pauseReasonRuntimeBacklog = "runtime_backlog"
	pauseReasonInferenceIdle  = "inference_idle"
	pauseReasonShutdown       = "shutdown"
)

func canonicalPauseReason(reason string) string {
	reason = strings.TrimSpace(reason)
	if reason == "" {
		return "unspecified"
	}
	return reason
}

func (s *Scheduler) pauseNewLoads(reason string) {
	if s == nil {
		return
	}
	reason = canonicalPauseReason(reason)
	s.loadPauseMu.Lock()
	defer s.loadPauseMu.Unlock()
	if s.loadPauseReasons == nil {
		s.loadPauseReasons = map[string]struct{}{}
	}
	if _, ok := s.loadPauseReasons[reason]; ok {
		s.loadsPaused.Store(true)
		return
	}
	s.loadPauseReasons[reason] = struct{}{}
	held := pauseReasonList(s.loadPauseReasons)
	if s.loadsPaused.Swap(true) {
		slog.Info("scheduler: load pause updated",
			"added", reason,
			"holds", held,
			"detail", describeLoadPauses(held),
		)
		return
	}
	slog.Info("scheduler: paused new loads",
		"reason", reason,
		"holds", held,
		"detail", describeLoadPauses(held),
	)
}

func (s *Scheduler) resumeLoads(reason string) {
	if s == nil {
		return
	}
	reason = canonicalPauseReason(reason)
	s.loadPauseMu.Lock()
	defer s.loadPauseMu.Unlock()
	if !s.loadsPaused.Swap(false) {
		return
	}
	was := pauseReasonList(s.loadPauseReasons)
	s.loadPauseReasons = nil
	slog.Info("scheduler: resumed new loads",
		"reason", reason,
		"was", was,
		"detail", describeLoadResume(reason),
	)
	if s.pending != nil {
		s.pending.notify()
	}
}

// setPolicyPauseReasons updates the training / defer / runtime-backlog holders.
// While any of those stay on, other holders (gpu job submit, music exclusive) stay too.
// An empty active set clears the whole latch, including those holders. That matches
// the old ResumeLoads on the policy ticker: when the GPU job is finished the ticker
// is what lets chat load again. WHY name it: the ticker used to resume with no reason.
func (s *Scheduler) setPolicyPauseReasons(active []string) {
	if s == nil {
		return
	}
	policy := []string{pauseReasonTrainingGPU, pauseReasonTrainingDefer, pauseReasonRuntimeBacklog}
	want := map[string]struct{}{}
	for _, r := range active {
		r = canonicalPauseReason(r)
		want[r] = struct{}{}
	}

	s.loadPauseMu.Lock()
	if s.loadPauseReasons == nil {
		s.loadPauseReasons = map[string]struct{}{}
	}
	before := pauseReasonList(s.loadPauseReasons)
	if len(want) == 0 {
		s.loadPauseReasons = nil
		resumed := s.loadsPaused.Swap(false)
		s.loadPauseMu.Unlock()
		if resumed {
			slog.Info("scheduler: resumed new loads",
				"reason", pauseReasonInferenceIdle,
				"was", before,
				"detail", describeLoadResume(pauseReasonInferenceIdle),
			)
			if s.pending != nil {
				s.pending.notify()
			}
		}
		return
	}

	var added, cleared []string
	for _, r := range policy {
		_, on := want[r]
		_, had := s.loadPauseReasons[r]
		switch {
		case on && !had:
			s.loadPauseReasons[r] = struct{}{}
			added = append(added, r)
		case !on && had:
			delete(s.loadPauseReasons, r)
			cleared = append(cleared, r)
		}
	}
	held := pauseReasonList(s.loadPauseReasons)
	if len(held) == 0 {
		s.loadPauseMu.Unlock()
		return
	}
	first := !s.loadsPaused.Swap(true)
	s.loadPauseMu.Unlock()
	switch {
	case first:
		reason := held[0]
		if len(added) > 0 {
			reason = added[0]
		}
		slog.Info("scheduler: paused new loads",
			"reason", reason,
			"holds", held,
			"detail", describeLoadPauses(held),
		)
	case len(added) > 0 || len(cleared) > 0:
		slog.Info("scheduler: load pause updated",
			"added", added,
			"cleared", cleared,
			"holds", held,
			"detail", describeLoadPauses(held),
		)
	}
}

// LoadPauseReasons returns the holders currently keeping new loads paused.
// Empty when loads are not paused. Order is stable.
func (s *Scheduler) LoadPauseReasons() []string {
	if s == nil || !s.loadsPaused.Load() {
		return nil
	}
	s.loadPauseMu.Lock()
	defer s.loadPauseMu.Unlock()
	return pauseReasonList(s.loadPauseReasons)
}

func pauseReasonList(reasons map[string]struct{}) []string {
	if len(reasons) == 0 {
		return nil
	}
	out := make([]string, 0, len(reasons))
	for r := range reasons {
		out = append(out, r)
	}
	sort.Strings(out)
	return out
}

func describeOnePause(reason string) string {
	switch {
	case reason == pauseReasonGgmlEviction:
		return "a loaded model is being evicted to free memory"
	case reason == pauseReasonTrainingGPU:
		return "a GPU job holds the card, so new chat loads wait"
	case reason == pauseReasonTrainingDefer:
		return "a deferred GPU job is waiting to start"
	case reason == pauseReasonRuntimeBacklog:
		return "the python runtime queue is busy"
	case reason == "training_oom":
		return "training is freeing GPU memory after an out-of-memory error"
	case strings.HasPrefix(reason, "gpu_job:"):
		return fmt.Sprintf("a %s job is taking the GPU", strings.TrimPrefix(reason, "gpu_job:"))
	case strings.HasPrefix(reason, "media_exclusive:"):
		return fmt.Sprintf("a %s job holds the GPU until it finishes", strings.TrimPrefix(reason, "media_exclusive:"))
	default:
		return reason
	}
}

func describeLoadPauses(reasons []string) string {
	if len(reasons) == 0 {
		return "new model loads are paused"
	}
	parts := make([]string, len(reasons))
	for i, r := range reasons {
		parts[i] = describeOnePause(r)
	}
	return strings.Join(parts, "; ")
}

func describeLoadResume(reason string) string {
	switch reason {
	case pauseReasonInferenceIdle:
		return "nothing is holding the GPU for a job or a runtime backlog"
	case pauseReasonShutdown:
		return "server is shutting down"
	case pauseReasonGgmlEviction:
		return "eviction finished"
	default:
		return describeOnePause(reason)
	}
}

// inferencePausedMessage is the HTTP 503 text for a chat or media call blocked by the latch.
func (s *Server) inferencePausedMessage() string {
	if surfaces := s.mediaExclusiveSurfaces(); len(surfaces) > 0 {
		return fmt.Sprintf("inference paused while a %s job holds the GPU; retry when that job finishes", joinAnd(surfaces))
	}
	var reasons []string
	if s != nil && s.sched != nil {
		reasons = s.sched.LoadPauseReasons()
	}
	for _, r := range reasons {
		switch {
		case strings.HasPrefix(r, "media_exclusive:"):
			return fmt.Sprintf("inference paused while a %s job holds the GPU; retry when that job finishes", strings.TrimPrefix(r, "media_exclusive:"))
		case r == pauseReasonRuntimeBacklog:
			return "inference paused while the python runtime queue is busy; retry when it drains"
		case r == pauseReasonTrainingDefer:
			return "inference paused while a deferred GPU job is waiting; retry when it starts or is cancelled"
		case strings.HasPrefix(r, "gpu_job:"):
			return fmt.Sprintf("inference paused while a %s job takes the GPU; retry when it finishes", strings.TrimPrefix(r, "gpu_job:"))
		case r == "training_oom":
			return "inference paused while training frees GPU memory after an out-of-memory error; retry shortly"
		case r == pauseReasonGgmlEviction:
			return "inference paused while a model is evicted to free memory; retry shortly"
		}
	}
	for _, r := range reasons {
		if r == pauseReasonTrainingGPU {
			return "inference paused while a GPU job is using the card; retry when it finishes"
		}
	}
	return "inference paused while a GPU job is using the card; retry when it finishes"
}

func joinAnd(parts []string) string {
	switch len(parts) {
	case 0:
		return ""
	case 1:
		return parts[0]
	case 2:
		return parts[0] + " and " + parts[1]
	default:
		return strings.Join(parts[:len(parts)-1], ", ") + ", and " + parts[len(parts)-1]
	}
}
