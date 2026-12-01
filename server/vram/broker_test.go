package vram

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"
)

type mockEvictor struct {
	mu    sync.Mutex
	order []string
}

func (m *mockEvictor) PauseNewLoads(reason string) {
	m.mu.Lock()
	m.order = append(m.order, "pause:"+reason)
	m.mu.Unlock()
}

func (m *mockEvictor) ResumeLoads(reason string) {
	m.mu.Lock()
	m.order = append(m.order, "resume:"+reason)
	m.mu.Unlock()
}

func (m *mockEvictor) UnloadAllRunners() {
	m.mu.Lock()
	m.order = append(m.order, "unload")
	m.mu.Unlock()
}

func (m *mockEvictor) UnloadAllRunnersForced() {
	m.mu.Lock()
	m.order = append(m.order, "unload_forced")
	m.mu.Unlock()
}

func (m *mockEvictor) steps() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]string, len(m.order))
	copy(out, m.order)
	return out
}

func TestPrepareForTrainingOrder(t *testing.T) {
	ev := &mockEvictor{}
	PrepareForTraining(context.Background(), ev, PauseReasonGPUJob("run_script"))
	want := []string{"pause:gpu_job:run_script", "unload_forced"}
	got := ev.steps()
	if len(got) != len(want) {
		t.Fatalf("steps %v want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("steps %v want %v", got, want)
		}
	}
}

func TestPrepareForRuntimeInferenceOrder(t *testing.T) {
	var handoff, resume bool
	rt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/internal/training-handoff":
			handoff = true
		case "/internal/inference/resume":
			resume = true
		default:
			http.NotFound(w, r)
		}
	}))
	defer rt.Close()

	t.Setenv("ZEROLLAMA_RUNTIME_URL", rt.URL)

	ev := &mockEvictor{}
	PrepareForRuntimeInference(context.Background(), ev)
	if got := ev.steps(); len(got) != 1 || got[0] != "unload" {
		t.Fatalf("evictor steps %v", got)
	}
	if !resume {
		t.Fatal("expected resume request")
	}
	_ = handoff
}

func TestPrepareForRuntimeInferenceSkipUnload(t *testing.T) {
	var resume bool
	rt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/inference/resume" {
			resume = true
		}
	}))
	defer rt.Close()
	t.Setenv("ZEROLLAMA_RUNTIME_URL", rt.URL)

	ev := &mockEvictor{}
	PrepareForRuntimeInference(context.Background(), ev, PrepareRuntimeOpts{SkipUnload: true})
	if got := ev.steps(); len(got) != 0 {
		t.Fatalf("expected no unload, got %v", got)
	}
	if !resume {
		t.Fatal("expected resume request")
	}
}

func TestPrepareForRuntimeInferenceForceUnload(t *testing.T) {
	var resume bool
	rt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/inference/resume" {
			resume = true
		}
	}))
	defer rt.Close()
	t.Setenv("ZEROLLAMA_RUNTIME_URL", rt.URL)

	ev := &mockEvictor{}
	PrepareForRuntimeInference(context.Background(), ev, PrepareRuntimeOpts{ForceUnload: true})
	if got := ev.steps(); len(got) != 1 || got[0] != "unload_forced" {
		t.Fatalf("evictor steps %v want [unload_forced]", got)
	}
	if !resume {
		t.Fatal("expected resume request")
	}
}

func TestPrepareForLegacyRunnerHandoff(t *testing.T) {
	var handoff bool
	rt := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/internal/training-handoff" {
			handoff = true
			w.WriteHeader(http.StatusOK)
			return
		}
		http.NotFound(w, r)
	}))
	defer rt.Close()

	t.Setenv("ZEROLLAMA_RUNTIME_URL", rt.URL)

	PrepareForLegacyRunner(context.Background())
	if !handoff {
		t.Fatal("expected training-handoff request")
	}
}
