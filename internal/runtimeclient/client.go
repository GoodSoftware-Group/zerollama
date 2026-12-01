// Package runtimeclient calls the optional zerollama Python inference sidecar.
package runtimeclient

import (
	"context"
	"encoding/json"
	"errors"
	"log/slog"
	"net/http"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/x/runtimeworker"
)

var (
	handoffClient       = &http.Client{Timeout: 30 * time.Second}
	goCoordPushWarnOnce sync.Once
)

func runtimeBaseURL() string {
	if u := strings.TrimSpace(runtimeworker.BaseURL()); u != "" {
		return strings.TrimSuffix(u, "/")
	}
	return envconfig.RuntimeURL()
}

// TrainingHandoff asks the Python runtime to release GPU memory (stops llama-server).
// purpose names the caller (gpu_job:run_script, media_exclusive:music, training_oom, …)
// so a refused sidecar is not logged as an anonymous training failure.
// Why called from a GPU job submit: after Go evicts ggml runners, a Python subprocess
// may still hold llama-server weights; handoff clears that VRAM.
// Operators also POST /internal/training-handoff manually; use /internal/inference/resume
// to run runtime generate again (see docs/runbooks/testing-smoke.md).
func TrainingHandoff(ctx context.Context, purpose string) {
	base := runtimeBaseURL()
	if base == "" {
		return
	}
	url := strings.TrimSuffix(base, "/") + "/internal/training-handoff"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		slog.Debug("runtime handoff: build request", "error", err, "purpose", purpose)
		return
	}
	resp, err := handoffClient.Do(req)
	if err != nil {
		logRuntimeHandoffFailure(url, purpose, err)
		return
	}
	resp.Body.Close()
	if resp.StatusCode >= 300 {
		slog.Warn("runtime handoff: unexpected status", "status", resp.StatusCode, "purpose", purpose, "url", url)
	}
}

// One refused sidecar produces several handoffs in the same submit (job queue, then
// the exclusive hold, then the training-gpu block). Log the first; keep the rest quiet.
var (
	handoffFailMu  sync.Mutex
	handoffFailKey string
	handoffFailAt  time.Time
)

func logRuntimeHandoffFailure(url, purpose string, err error) {
	refused := errors.Is(err, syscall.ECONNREFUSED) || strings.Contains(err.Error(), "connection refused")
	key := url
	if refused {
		key += "|refused"
	} else {
		key += "|" + err.Error()
	}
	handoffFailMu.Lock()
	repeat := key == handoffFailKey && time.Since(handoffFailAt) < 2*time.Second
	if !repeat {
		handoffFailKey = key
		handoffFailAt = time.Now()
	}
	handoffFailMu.Unlock()

	msg := "runtime handoff: request failed"
	attrs := []any{"url", url, "error", err}
	if purpose != "" {
		attrs = append(attrs, "purpose", purpose)
	}
	if refused {
		msg = "runtime handoff: python runtime is not listening"
		attrs = append(attrs, "detail", "the inference sidecar is down, so nothing was released there")
	}
	if repeat {
		slog.Debug(msg, attrs...)
		return
	}
	slog.Warn(msg, attrs...)
}

// PushGoCoordination updates Python /health with Go-side training defer and policy flags.
func PushGoCoordination(ctx context.Context, snap map[string]any) {
	base := runtimeBaseURL()
	if base == "" || snap == nil {
		return
	}
	body, err := json.Marshal(snap)
	if err != nil {
		return
	}
	url := strings.TrimSuffix(base, "/") + "/internal/go-coordination"
	req, err := http.NewRequestWithContext(
		ctx, http.MethodPost, url, strings.NewReader(string(body)),
	)
	if err != nil {
		slog.Debug("runtime go-coordination: build request", "error", err)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := handoffClient.Do(req)
	if err != nil {
		goCoordPushWarnOnce.Do(func() {
			slog.Warn(
				"runtime go-coordination: push failed (defer admission mirror may go stale)",
				"error", err,
			)
		})
		return
	}
	resp.Body.Close()
	if resp.StatusCode >= 300 {
		goCoordPushWarnOnce.Do(func() {
			slog.Warn(
				"runtime go-coordination: unexpected status (defer admission mirror may go stale)",
				"status", resp.StatusCode,
			)
		})
	}
}

// SetTrainingGPUBusy tells the Python runtime whether Go training currently occupies the GPU.
// Used for VRAM admission reserve while the runtime may still be RUNNING (before handoff).
func SetTrainingGPUBusy(ctx context.Context, busy bool) {
	base := runtimeBaseURL()
	if base == "" {
		return
	}
	url := strings.TrimSuffix(base, "/") + "/internal/training-gpu-busy"
	body := `{"busy":false}`
	if busy {
		body = `{"busy":true}`
	}
	req, err := http.NewRequestWithContext(
		ctx, http.MethodPost, url, strings.NewReader(body),
	)
	if err != nil {
		slog.Debug("runtime training-gpu-busy: build request", "error", err)
		return
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := handoffClient.Do(req)
	if err != nil {
		slog.Debug("runtime training-gpu-busy: request failed", "error", err)
		return
	}
	resp.Body.Close()
	if resp.StatusCode >= 300 {
		slog.Warn("runtime training-gpu-busy: unexpected status", "status", resp.StatusCode)
	}
}

// ResumeInference asks the Python runtime to accept inference again after training-handoff.
func ResumeInference(ctx context.Context) {
	base := runtimeBaseURL()
	if base == "" {
		return
	}
	url := strings.TrimSuffix(base, "/") + "/internal/inference/resume"
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, nil)
	if err != nil {
		slog.Debug("runtime resume: build request", "error", err)
		return
	}
	resp, err := handoffClient.Do(req)
	if err != nil {
		slog.Warn("runtime resume: request failed", "error", err)
		return
	}
	resp.Body.Close()
	if resp.StatusCode >= 300 {
		slog.Warn("runtime resume: unexpected status", "status", resp.StatusCode)
	}
}
