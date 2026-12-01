package server

import (
	"strings"
	"testing"
)

func TestGPUJobsUnavailableRepeatsStartError(t *testing.T) {
	s := &Server{gpuJobsErr: "training worker: embedded Python 3.10+ required for training (got 3.9 from libpython)"}
	got := s.gpuJobsUnavailable("video generation")
	if !strings.Contains(got, "got 3.9") {
		t.Fatalf("got %q", got)
	}
	if strings.Contains(got, "ZEROLLAMA_GPU_JOBS=true") {
		t.Fatalf("start failure must not tell the operator to flip a flag that is already on: %q", got)
	}
}

func TestGPUJobsUnavailableFlagOff(t *testing.T) {
	t.Setenv("ZEROLLAMA_GPU_JOBS", "0")
	got := (&Server{}).gpuJobsUnavailable("music generation")
	if !strings.Contains(got, "ZEROLLAMA_GPU_JOBS=true") {
		t.Fatalf("got %q", got)
	}
}
