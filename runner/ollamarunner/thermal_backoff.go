package ollamarunner

import (
	"log/slog"
	"os"
	"strings"
	"sync"
	"time"
)

// Thermal relief for long Metal prefills. Success metric is lower GPU duty cycle
// (heat), not higher tok/s. Decode batches are never delayed.
//
// Apple: fair = elevated; serious/critical = apps should reduce CPU/GPU.
// On this M5 Max a sustained 27B prefill cliffs tok/s while still at fair, so
// after a few prefill chunks we apply a mild gap at fair. Short prompts stay
// full speed at fair.

const (
	thermalNominal  = 0
	thermalFair     = 1
	thermalSerious  = 2
	thermalCritical = 3

	thermalPollMin  = 2 * time.Second
	thermalExitHold = 30 * time.Second

	// Prefill chunks before fair relief engages (default num_batch 512).
	thermalFairMinChunks = 2

	thermalGapFair     = 20 * time.Millisecond
	thermalGapSerious  = 50 * time.Millisecond
	thermalGapCritical = 100 * time.Millisecond

	thermalBatchSerious  = 256
	thermalBatchCritical = 128
)

type thermalController struct {
	mu sync.Mutex

	disabled bool

	raw        int
	level      int
	highStreak int
	belowSince time.Time
	lastPoll   time.Time

	prefillChunks int
	loggedLevel   int
	loggedInit    bool
}

var (
	thermal     = &thermalController{}
	thermalRead = platformThermalState
)

func init() {
	thermal.disabled = thermalBackoffDisabled()
}

func thermalBackoffDisabled() bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv("ZEROLLAMA_THERMAL_BACKOFF")))
	switch v {
	case "0", "false", "no", "off":
		return true
	default:
		return false
	}
}

func thermalNotePrefill() {
	thermal.mu.Lock()
	defer thermal.mu.Unlock()
	thermal.prefillChunks++
}

func thermalNoteDecode() {
	thermal.mu.Lock()
	defer thermal.mu.Unlock()
	thermal.prefillChunks = 0
}

func clampThermal(n int) int {
	if n < thermalNominal {
		return thermalNominal
	}
	if n > thermalCritical {
		return thermalCritical
	}
	return n
}

func (c *thermalController) pollLocked(now time.Time) {
	if c.disabled {
		c.level = thermalNominal
		c.raw = thermalNominal
		return
	}
	if !c.lastPoll.IsZero() && now.Sub(c.lastPoll) < thermalPollMin {
		return
	}
	c.lastPoll = now
	c.raw = clampThermal(thermalRead())

	if c.raw >= c.level && c.raw > thermalNominal {
		if c.raw > c.level {
			c.highStreak++
			need := 2
			if c.level == thermalNominal && c.raw == thermalFair {
				need = 1
			}
			if c.highStreak >= need {
				c.level = c.raw
				c.highStreak = 0
				c.belowSince = time.Time{}
			}
		} else {
			c.highStreak = 0
			c.belowSince = time.Time{}
		}
		return
	}

	c.highStreak = 0
	if c.raw < c.level {
		if c.belowSince.IsZero() {
			c.belowSince = now
		}
		if now.Sub(c.belowSince) >= thermalExitHold {
			c.level = c.raw
			c.belowSince = time.Time{}
		}
		return
	}
	c.belowSince = time.Time{}
}

func (c *thermalController) snapshot(now time.Time) (level, chunks int, disabled bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.pollLocked(now)
	if !c.loggedInit {
		c.loggedInit = true
		c.loggedLevel = c.level
		if c.disabled {
			slog.Info("thermal backoff disabled", "env", "ZEROLLAMA_THERMAL_BACKOFF")
		}
	} else if c.level != c.loggedLevel {
		prev := c.loggedLevel
		c.loggedLevel = c.level
		if !c.disabled {
			if c.level > thermalNominal {
				slog.Info("thermal relief on",
					"level", thermalName(c.level),
					"raw", thermalName(c.raw),
					"prefill_chunks", c.prefillChunks,
					"was", thermalName(prev),
				)
			} else {
				slog.Info("thermal relief off", "raw", thermalName(c.raw))
			}
		}
	}
	return c.level, c.prefillChunks, c.disabled
}

func thermalName(n int) string {
	switch n {
	case thermalFair:
		return "fair"
	case thermalSerious:
		return "serious"
	case thermalCritical:
		return "critical"
	default:
		return "nominal"
	}
}

// PrefillGap returns idle time after a prefill compute before the next chunk.
func PrefillGap() time.Duration {
	level, chunks, disabled := thermal.snapshot(time.Now())
	if disabled || level <= thermalNominal {
		return 0
	}
	switch level {
	case thermalFair:
		if chunks < thermalFairMinChunks {
			return 0
		}
		return thermalGapFair
	case thermalSerious:
		return thermalGapSerious
	default:
		return thermalGapCritical
	}
}

// PrefillBatchCap returns the max tokens for the next prefill chunk.
func PrefillBatchCap(defaultBatch int) int {
	if defaultBatch <= 0 {
		return defaultBatch
	}
	level, _, disabled := thermal.snapshot(time.Now())
	if disabled {
		return defaultBatch
	}
	switch level {
	case thermalSerious:
		if defaultBatch > thermalBatchSerious {
			return thermalBatchSerious
		}
	case thermalCritical:
		if defaultBatch > thermalBatchCritical {
			return thermalBatchCritical
		}
	}
	return defaultBatch
}

func resetThermalForTest(disabled bool) {
	thermal.mu.Lock()
	defer thermal.mu.Unlock()
	thermal.disabled = disabled
	thermal.raw = 0
	thermal.level = 0
	thermal.highStreak = 0
	thermal.belowSince = time.Time{}
	thermal.lastPoll = time.Time{}
	thermal.prefillChunks = 0
	thermal.loggedLevel = 0
	thermal.loggedInit = false
}
