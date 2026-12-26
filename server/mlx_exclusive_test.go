package server

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/ollama/ollama/types/model"
)

func TestFindOtherMLXRunnerExclusive(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_EXCLUSIVE", "1")
	s := InitScheduler(t.Context())
	peer := &runnerRef{
		model:    &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}, ShortName: "qwen-mlx"},
		modelKey: "peer-key",
	}
	pendingModel := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}, ShortName: "gemma-mlx"}
	s.loadedMu.Lock()
	s.loaded["peer-key"] = peer
	s.loadedMu.Unlock()

	pending := &LlmRequest{model: pendingModel}
	got, err := s.findOtherMLXRunner(pending)
	if err != nil {
		t.Fatal(err)
	}
	if got != peer {
		t.Fatalf("want peer evicted, got %#v", got)
	}

	t.Setenv("ZEROLLAMA_MLX_EXCLUSIVE", "0")
	got, err = s.findOtherMLXRunner(pending)
	if err != nil || got != nil {
		t.Fatalf("exclusive off → no victim, got=%v err=%v", got, err)
	}
}

func TestFindOtherMLXRunnerProtectedBusy(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_EXCLUSIVE", "1")
	s := InitScheduler(t.Context())
	peer := &runnerRef{
		model:    &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}, ShortName: "held-mlx"},
		modelKey: "digest:held",
	}
	s.loadedMu.Lock()
	s.loaded["digest:held"] = peer
	s.loadedMu.Unlock()
	release := s.mlxGate.beginFulfillment("digest:held", "fulfill:complete:test", fulfillmentComplete)
	defer release()

	pending := &LlmRequest{
		model: &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}, ShortName: "gemma-mlx"},
	}
	got, err := s.findOtherMLXRunner(pending)
	if got != nil {
		t.Fatalf("protected peer must not be eviction victim: %#v", got)
	}
	if !errors.Is(err, ErrMLXExclusiveBusy) {
		t.Fatalf("want ErrMLXExclusiveBusy, got %v", err)
	}
}

func TestDeferMLXExclusiveEvictKeepsWarmPeer(t *testing.T) {
	s := InitScheduler(t.Context())
	peer := &runnerRef{
		modelKey:        "digest:gemma",
		sessionDuration: 30 * time.Minute,
		expiresAt:       time.Now().Add(20 * time.Minute),
	}
	pendingModel := &Model{
		ShortName: "qwen",
		Digest:    "qwen",
		Config:    model.ConfigV2{ModelFormat: "safetensors"},
	}
	release := s.mlxGate.begin(schedulerModelKey(pendingModel), "bg:qwen", mlxClassBackground, mlxQoS{})
	defer release()
	pending := &LlmRequest{model: pendingModel}
	if !s.deferMLXExclusiveEvict(pending, peer) {
		t.Fatal("background request must wait out the peer keep-alive")
	}

	sInteractive := InitScheduler(t.Context())
	releaseInteractive := sInteractive.mlxGate.begin(schedulerModelKey(pendingModel), "hermes:1", mlxClassInteractive, mlxQoS{})
	defer releaseInteractive()
	if sInteractive.deferMLXExclusiveEvict(&LlmRequest{model: pendingModel}, peer) {
		t.Fatal("interactive request must be allowed to evict")
	}

	sAux := InitScheduler(t.Context())
	releaseAux := sAux.mlxGate.begin(schedulerModelKey(pendingModel), "aux:side", mlxClassAuxiliary, mlxQoS{})
	defer releaseAux()
	if !sAux.deferMLXExclusiveEvict(&LlmRequest{model: pendingModel}, peer) {
		t.Fatal("auxiliary request must wait out the peer keep-alive")
	}

	sOpen := InitScheduler(t.Context())
	if sOpen.deferMLXExclusiveEvict(&LlmRequest{model: pendingModel}, peer) {
		t.Fatal("a request with no session class may evict; park keeps the prefix")
	}

	peer.expiresAt = time.Now().Add(-time.Minute)
	if s.deferMLXExclusiveEvict(pending, peer) {
		t.Fatal("expired keep-alive must not block a lower-class load")
	}
}

// The judge has no prompt_cache_key, so it never begins a gate slot. The
// slot lookup then saw an empty class and exclusive-unloaded gemma. The
// Hermes retry found a new process and prefilled every token.
func TestUnkeyedBackgroundDoesNotEvictWarmGemma(t *testing.T) {
	s := InitScheduler(t.Context())
	peer := &runnerRef{
		modelKey:        "digest:gemma",
		sessionDuration: 30 * time.Minute,
		expiresAt:       time.Now().Add(20 * time.Minute),
	}
	pendingModel := &Model{
		ShortName: "qwen3.6:35b-a3b-mlx",
		Digest:    "qwen",
		Config:    model.ConfigV2{ModelFormat: "safetensors"},
	}
	ctx := ctxWithMLXScheduleHints(context.Background(), mlxScheduleHints{Route: "openai", Stream: false})
	opts := map[string]any{"zerollama": map[string]any{"qos_class": "background"}}
	pending := &LlmRequest{ctx: runnerSchedContext(ctx, pendingModel, opts), model: pendingModel}
	if !s.deferMLXExclusiveEvict(pending, peer) {
		t.Fatal("unkeyed background judge must leave the warm gemma session loaded")
	}

	streamCtx := ctxWithMLXScheduleHints(context.Background(), mlxScheduleHints{Route: "openai", Stream: true})
	aux := &LlmRequest{ctx: runnerSchedContext(streamCtx, pendingModel, nil), model: pendingModel}
	if !s.deferMLXExclusiveEvict(aux, peer) {
		t.Fatal("unkeyed auxiliary call must leave the warm gemma session loaded")
	}

	interactive := &LlmRequest{
		ctx:   runnerSchedContext(ctx, pendingModel, map[string]any{"zerollama": map[string]any{"qos_class": "interactive"}}),
		model: pendingModel,
	}
	if s.deferMLXExclusiveEvict(interactive, peer) {
		t.Fatal("interactive request must be allowed to evict")
	}
}
