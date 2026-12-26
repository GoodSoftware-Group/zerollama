package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"time"

	"github.com/ollama/ollama/envconfig"
)

// ErrMLXExclusiveBusy is returned when another MLX runner is fulfillment-protected
// and cannot be evicted for exclusive residency.
var ErrMLXExclusiveBusy = errors.New(
	"another MLX model is pinned or in an exclusive session; " +
		"finish that session or unload it before loading a second safetensors model",
)

// findOtherMLXRunner returns another loaded safetensors/MLX runner that should
// yield before pending loads. Darwin default is one MLX resident at a time
// (ZEROLLAMA_MLX_EXCLUSIVE) so dual large models do not jetsam mid-turn.
// If the only peer is fulfillment-protected, returns (nil, ErrMLXExclusiveBusy).
func (s *Scheduler) findOtherMLXRunner(pending *LlmRequest) (*runnerRef, error) {
	if pending == nil || pending.model == nil || !pending.model.IsMLX() {
		return nil, nil
	}
	if !envconfig.MLXExclusive() {
		return nil, nil
	}
	pendingKey := schedulerModelKey(pending.model)
	protected := s.mlxGate.protectedModelKeys()

	s.loadedMu.Lock()
	defer s.loadedMu.Unlock()
	var protectedPeer *runnerRef
	for key, r := range s.loaded {
		if r == nil || key == pendingKey {
			continue
		}
		if r.model == nil || !r.model.IsMLX() {
			continue
		}
		if _, skip := protected[r.modelKey]; skip {
			protectedPeer = r
			continue
		}
		slog.Info("mlx exclusive: will unload other MLX before load",
			"pending", pending.model.ShortName,
			"evict", r.model.ShortName,
			"evict_key", r.modelKey,
		)
		return r, nil
	}
	if protectedPeer != nil {
		name := protectedPeer.modelKey
		if protectedPeer.model != nil && protectedPeer.model.ShortName != "" {
			name = protectedPeer.model.ShortName
		}
		return nil, fmt.Errorf("%w (held: %s)", ErrMLXExclusiveBusy, name)
	}
	return nil, nil
}

type mlxExclusiveClassKey struct{}

func ctxWithMLXExclusiveClass(ctx context.Context, class mlxSessionClass) context.Context {
	if ctx == nil {
		ctx = context.Background()
	}
	return context.WithValue(ctx, mlxExclusiveClassKey{}, class)
}

func mlxExclusiveClassFromCtx(ctx context.Context) (mlxSessionClass, bool) {
	if ctx == nil {
		return mlxClassUnknown, false
	}
	class, ok := ctx.Value(mlxExclusiveClassKey{}).(mlxSessionClass)
	return class, ok
}

// requestSessionClass is the class exclusive eviction has to see. An unkeyed
// MLX call does not begin a gate slot, and the slot for the model it is
// about to load is empty. Reading that empty slot made a background judge
// look unclassified, so it unloaded the warm gemma session and the next
// Hermes turn cold-prefilled.
func requestSessionClass(ctx context.Context, m *Model, opts map[string]any) mlxSessionClass {
	raw := ""
	if m != nil && m.IsMLX() {
		raw = mlxSessionKey(opts)
	}
	class, qos := classifyMLXSession(raw, mlxScheduleHintsFromCtx(ctx), opts)
	if qos.Fulfillment.Active() {
		return mlxClassInteractive
	}
	return class
}

// runnerSchedContext carries that class onto GetRunner. scheduleSessionMeta
// is not called again: it writes a shared cache key back into opts.
func runnerSchedContext(ctx context.Context, m *Model, opts map[string]any) context.Context {
	return ctxWithMLXExclusiveClass(ctx, requestSessionClass(ctx, m, opts))
}

// deferMLXExclusiveEvict reports that pending must wait instead of unloading peer.
// Interactive work, and a request with no session class, may take the only MLX
// slot — close parks the prefix first. Background and auxiliary work leave a
// peer alone while its keep-alive (or an in-flight turn) still holds it, so a
// short side request cannot wipe a warm prompt cache.
func (s *Scheduler) deferMLXExclusiveEvict(pending *LlmRequest, peer *runnerRef) bool {
	if s == nil || pending == nil || pending.model == nil || peer == nil {
		return false
	}
	now := time.Now()
	if !mlxPeerResidencyHeld(peer, now) {
		return false
	}
	class, ok := mlxExclusiveClassFromCtx(pending.ctx)
	if !ok {
		incomingKey := schedulerModelKey(pending.model)
		s.mlxGate.mu.Lock()
		_, class, _ = s.mlxGate.hotSlot(incomingKey, now)
		s.mlxGate.mu.Unlock()
	}
	switch class {
	case mlxClassBackground, mlxClassAuxiliary:
		return true
	default:
		return false
	}
}

// mlxPeerResidencyHeld is true while the runner is in a request or its
// keep-alive has not fired. expiresAt is zero until the first idle period;
// a positive session duration still counts as held so a just-loaded model
// is not treated as expired.
func mlxPeerResidencyHeld(peer *runnerRef, now time.Time) bool {
	if peer == nil {
		return false
	}
	peer.refMu.Lock()
	defer peer.refMu.Unlock()
	if peer.refCount > 0 {
		return true
	}
	if peer.sessionDuration <= 0 {
		return false
	}
	return peer.expiresAt.IsZero() || now.Before(peer.expiresAt)
}
