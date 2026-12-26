package ollamarunner

import (
	"testing"
	"time"
)

func TestPrefillGapFairNeedsSustainedChunks(t *testing.T) {
	resetThermalForTest(false)
	thermalRead = func() int { return thermalFair }
	defer func() { thermalRead = platformThermalState }()

	// Force poll
	thermal.mu.Lock()
	thermal.lastPoll = time.Time{}
	thermal.mu.Unlock()

	if g := PrefillGap(); g != 0 {
		t.Fatalf("fair with 0 chunks: gap=%v want 0", g)
	}

	thermalNotePrefill()
	thermal.mu.Lock()
	thermal.lastPoll = time.Time{}
	thermal.mu.Unlock()
	if g := PrefillGap(); g != 0 {
		t.Fatalf("fair with 1 chunk: gap=%v want 0", g)
	}

	thermalNotePrefill()
	thermal.mu.Lock()
	thermal.lastPoll = time.Time{}
	thermal.mu.Unlock()
	if g := PrefillGap(); g != thermalGapFair {
		t.Fatalf("fair with 2 chunks: gap=%v want %v", g, thermalGapFair)
	}
}

func TestPrefillGapSeriousImmediate(t *testing.T) {
	resetThermalForTest(false)
	thermalRead = func() int { return thermalSerious }
	defer func() { thermalRead = platformThermalState }()

	// Two polls to enter serious (from nominal)
	for i := 0; i < 2; i++ {
		thermal.mu.Lock()
		thermal.lastPoll = time.Time{}
		thermal.mu.Unlock()
		_ = PrefillGap()
	}
	if g := PrefillGap(); g != thermalGapSerious {
		t.Fatalf("serious gap=%v want %v", g, thermalGapSerious)
	}
}

func TestPrefillGapDisabled(t *testing.T) {
	resetThermalForTest(true)
	thermalRead = func() int { return thermalCritical }
	defer func() { thermalRead = platformThermalState }()

	thermal.mu.Lock()
	thermal.lastPoll = time.Time{}
	thermal.mu.Unlock()
	if g := PrefillGap(); g != 0 {
		t.Fatalf("disabled: gap=%v want 0", g)
	}
}

func TestPrefillBatchCapSeriousCritical(t *testing.T) {
	resetThermalForTest(false)
	thermalRead = func() int { return thermalCritical }
	defer func() { thermalRead = platformThermalState }()

	for i := 0; i < 2; i++ {
		thermal.mu.Lock()
		thermal.lastPoll = time.Time{}
		thermal.mu.Unlock()
		_ = PrefillBatchCap(512)
	}
	if got := PrefillBatchCap(512); got != thermalBatchCritical {
		t.Fatalf("critical cap=%d want %d", got, thermalBatchCritical)
	}

	resetThermalForTest(false)
	thermalRead = func() int { return thermalSerious }
	for i := 0; i < 2; i++ {
		thermal.mu.Lock()
		thermal.lastPoll = time.Time{}
		thermal.mu.Unlock()
		_ = PrefillBatchCap(512)
	}
	if got := PrefillBatchCap(512); got != thermalBatchSerious {
		t.Fatalf("serious cap=%d want %d", got, thermalBatchSerious)
	}
}

func TestThermalExitHysteresis(t *testing.T) {
	resetThermalForTest(false)
	thermalRead = func() int { return thermalSerious }
	defer func() { thermalRead = platformThermalState }()

	now := time.Now()
	thermal.mu.Lock()
	thermal.lastPoll = time.Time{}
	thermal.pollLocked(now)
	thermal.lastPoll = time.Time{}
	thermal.pollLocked(now.Add(time.Second))
	if thermal.level != thermalSerious {
		t.Fatalf("level=%d want serious", thermal.level)
	}
	thermalRead = func() int { return thermalNominal }
	thermal.lastPoll = time.Time{}
	thermal.pollLocked(now.Add(2 * time.Second))
	if thermal.level != thermalSerious {
		t.Fatalf("should still be serious during exit hold, got %d", thermal.level)
	}
	thermal.lastPoll = time.Time{}
	thermal.pollLocked(now.Add(2*time.Second + thermalExitHold))
	if thermal.level != thermalNominal {
		t.Fatalf("after exit hold level=%d want nominal", thermal.level)
	}
	thermal.mu.Unlock()
}

func TestThermalNoteDecodeResetsChunks(t *testing.T) {
	resetThermalForTest(false)
	thermalNotePrefill()
	thermalNotePrefill()
	thermalNoteDecode()
	thermal.mu.Lock()
	n := thermal.prefillChunks
	thermal.mu.Unlock()
	if n != 0 {
		t.Fatalf("chunks after decode=%d want 0", n)
	}
}
