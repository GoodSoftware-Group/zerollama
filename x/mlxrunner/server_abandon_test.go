package mlxrunner

import (
	"context"
	"testing"
	"time"
)

func TestPrefillProgressDoesNotWaitForAStuckHandler(t *testing.T) {
	ch := make(chan CompletionResponse, completionResponseBuffer)
	done := make(chan struct{})
	go func() {
		defer close(done)
		for i := 1; i <= 32; i++ {
			emitPrefillProgress(context.Background(), ch, i*2048, 65975)
		}
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("prefill progress blocked without a reader")
	}
	if got := len(ch); got != 32 {
		t.Fatalf("buffered %d progress updates, want 32", got)
	}
}

func TestReleaseCompletionUnblocksABlockedPrefillSend(t *testing.T) {
	ch := make(chan CompletionResponse)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		select {
		case <-ctx.Done():
		case ch <- CompletionResponse{PrefillProcessed: 40960, PrefillTotal: 65975}:
		}
		close(ch)
	}()
	releaseCompletion(cancel, ch)
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("prefill send stayed blocked after the client left")
	}
}
