package server

import (
	"context"
	"strings"
	"testing"
	"time"
)

func TestLoadPauseReasonsNameTheHolder(t *testing.T) {
	schedCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched := InitScheduler(schedCtx)

	if got := sched.LoadPauseReasons(); len(got) != 0 {
		t.Fatalf("reasons=%v", got)
	}
	sched.PauseNewLoads("gpu_job:run_script")
	sched.PauseNewLoads("gpu_job:run_script")
	sched.PauseNewLoads(pauseReasonFromMedia("music"))
	got := sched.LoadPauseReasons()
	if strings.Join(got, ",") != "gpu_job:run_script,media_exclusive:music" {
		t.Fatalf("reasons=%v", got)
	}

	sched.setPolicyPauseReasons([]string{pauseReasonTrainingGPU})
	got = sched.LoadPauseReasons()
	if strings.Join(got, ",") != "gpu_job:run_script,media_exclusive:music,training_gpu" {
		t.Fatalf("reasons=%v", got)
	}

	// Policy idle must not leave the gpu-job label latched forever.
	sched.setPolicyPauseReasons(nil)
	if sched.LoadsPaused() {
		t.Fatal("policy idle should clear the latch when it is the last word")
	}
	if got := sched.LoadPauseReasons(); len(got) != 0 {
		t.Fatalf("reasons=%v", got)
	}
}

func pauseReasonFromMedia(surface string) string {
	return "media_exclusive:" + surface
}

func TestSetPolicyPauseKeepsMediaHold(t *testing.T) {
	schedCtx, cancel := context.WithCancel(context.Background())
	defer cancel()
	sched := InitScheduler(schedCtx)

	sched.PauseNewLoads("media_exclusive:music")
	sched.setPolicyPauseReasons([]string{pauseReasonRuntimeBacklog, pauseReasonTrainingGPU})
	sched.setPolicyPauseReasons([]string{pauseReasonTrainingGPU})
	got := sched.LoadPauseReasons()
	if strings.Join(got, ",") != "media_exclusive:music,training_gpu" {
		t.Fatalf("reasons=%v", got)
	}
	if !sched.LoadsPaused() {
		t.Fatal("expected loads to stay paused")
	}
}

func TestDescribeLoadPauseMusic(t *testing.T) {
	got := describeLoadPauses([]string{"media_exclusive:music", "gpu_job:run_script"})
	if !strings.Contains(got, "music job holds the GPU") || !strings.Contains(got, "run_script job") {
		t.Fatalf("detail=%q", got)
	}
	msg := (&Server{}).inferencePausedMessage()
	if !strings.Contains(msg, "GPU job") {
		t.Fatalf("msg=%q", msg)
	}
}

func TestExclusiveHoldSessionKeyUsesSurface(t *testing.T) {
	t.Setenv("ZEROLLAMA_RUNTIME_URL", "")
	t.Setenv("ZEROLLAMA_BLOCK_INFERENCE_DURING_TRAINING", "1")
	s := &Server{sched: &Scheduler{
		mlxGate: *newMLXAgentGate(),
		pending: newPendingQueue(8),
	}}
	s.acquireMediaExclusiveGPU(context.Background(), "music", "job-m")
	deadline := time.Now().Add(2 * time.Second)
	var hold fulfillmentHold
	var ok bool
	var reasons []string
	for time.Now().Before(deadline) {
		hold, ok = s.sched.mlxGate.fulfillmentActive(time.Now())
		reasons = s.sched.LoadPauseReasons()
		if ok && hold.sessionKey == "music:exclusive:job-m" && strings.Contains(strings.Join(reasons, ","), "media_exclusive:music") {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if !ok || hold.sessionKey != "music:exclusive:job-m" {
		t.Fatalf("session=%q ok=%v", hold.sessionKey, ok)
	}
	if !strings.Contains(strings.Join(reasons, ","), "media_exclusive:music") {
		t.Fatalf("reasons=%v", reasons)
	}
}

func TestMediaRejectMessage(t *testing.T) {
	if got := mediaRejectMessage([]byte(`{"error":{"message":"model is required","type":"invalid_request_error"}}`)); got != "model is required" {
		t.Fatalf("got %q", got)
	}
	if got := mediaRejectMessage([]byte(`{"error":"nope"}`)); got != "nope" {
		t.Fatalf("got %q", got)
	}
	if got := mediaRejectMessage([]byte(`{"error":{"message":"media missing","code":"media_missing"}}`)); got != "media_missing: media missing" {
		t.Fatalf("got %q", got)
	}
}
