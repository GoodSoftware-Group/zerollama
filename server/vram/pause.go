package vram

import "strings"

// Pause reason labels shared with the scheduler log and /api/status.
// WHY here: the training worker and the media exclusive hold both pause loads,
// and neither should invent a private spelling of the same event.
const (
	// PauseReasonTrainingOOM is the torch OOM callback reclaiming VRAM before retry.
	PauseReasonTrainingOOM = "training_oom"
)

// PauseReasonGPUJob is the pause taken before a train, grpo, or run_script submit.
func PauseReasonGPUJob(kind string) string {
	kind = strings.TrimSpace(kind)
	if kind == "" {
		kind = "job"
	}
	return "gpu_job:" + kind
}

// PauseReasonMedia is the exclusive GPU lease for a video or music job.
func PauseReasonMedia(surface string) string {
	surface = strings.TrimSpace(surface)
	if surface == "" {
		surface = "media"
	}
	return "media_exclusive:" + surface
}
