package server

import (
	"fmt"

	"github.com/ollama/ollama/envconfig"
)

// gpuJobsUnavailable is the 503 text when video or music has no worker.
// WHY not "set ZEROLLAMA_GPU_JOBS=true" in every case: the flag defaults on, and a
// failed embed (old libpython) leaves training nil with the flag still true.
func (s *Server) gpuJobsUnavailable(what string) string {
	if s != nil && s.gpuJobsErr != "" {
		return fmt.Sprintf("%s is unavailable because the GPU job worker failed to start: %s", what, s.gpuJobsErr)
	}
	if !envconfig.GPUJobsEnabled(true) {
		return fmt.Sprintf("%s requires ZEROLLAMA_GPU_JOBS=true (embedded GPU job worker; alias OLLAMA_TRAINING)", what)
	}
	return fmt.Sprintf("%s is unavailable: the GPU job worker is not running", what)
}
