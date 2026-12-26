package server

import (
	"context"
	"net/http"
	"testing"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
)

func TestEnqueueChatStreamErrorOmitsStopFinish(t *testing.T) {
	ch := make(chan any, 4)
	var sentDone bool
	enqueueChatStreamError(ch, "m", &sentDone, "runner exited", http.StatusServiceUnavailable)
	close(ch)

	var gotStop, gotError bool
	var errCause, doneReason any
	var n int
	for v := range ch {
		n++
		switch msg := v.(type) {
		case api.ChatResponse:
			if msg.Done && msg.DoneReason == "stop" {
				gotStop = true
			}
		case gin.H:
			if msg["error"] == "runner exited" {
				gotError = true
				errCause = msg["cause"]
				doneReason = msg["done_reason"]
			}
		}
	}
	if gotStop {
		t.Fatal("empty stop finish hides the error from OpenAI clients")
	}
	if n != 1 {
		t.Fatalf("expected one error chunk, got %d", n)
	}
	if !gotError {
		t.Fatal("expected error chunk")
	}
	if errCause != causeHostUnstable {
		t.Fatalf("expected cause=host_unstable, got %v", errCause)
	}
	if doneReason != "error" {
		t.Fatalf("done_reason=%v", doneReason)
	}
	if !sentDone {
		t.Fatal("expected sentDone to be set")
	}
}

func TestMissingDoneStreamErrorIsNotStop(t *testing.T) {
	msg, status := missingDoneStreamError(nil)
	if msg == "" || status != http.StatusInternalServerError {
		t.Fatalf("msg=%q status=%d", msg, status)
	}
	msg, status = missingDoneStreamError(context.Canceled)
	if status != 499 || msg != "client disconnected" {
		t.Fatalf("cancel msg=%q status=%d", msg, status)
	}
}

func TestKeepaliveStartsImmediately(t *testing.T) {
	ch := make(chan any, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	go runChatStreamKeepalive(ctx, ch, "gemma4:26b-optiq", time.Hour)
	select {
	case v := <-ch:
		msg, ok := v.(api.ChatResponse)
		if !ok {
			t.Fatalf("type %T", v)
		}
		if msg.Status != "keepalive" {
			t.Fatalf("status %q", msg.Status)
		}
	case <-time.After(200 * time.Millisecond):
		t.Fatal("no keepalive before the interval")
	}
}

func TestKeepaliveUnblocksWhenClientLeaves(t *testing.T) {
	ch := make(chan any)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		runChatStreamKeepalive(ctx, ch, "gemma4:26b-optiq", time.Hour)
		close(done)
	}()
	time.Sleep(50 * time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("keepalive stayed blocked after the client left")
	}
}

func TestPrefillStatusReachesAWaitingClient(t *testing.T) {
	ch := make(chan any, 1)
	if !emitMLXPrefillStatus(context.Background(), ch, "gemma4:26b-optiq", 40960, 65975, "", false) {
		t.Fatal("prefill status was treated as a token")
	}
	select {
	case v := <-ch:
		msg, ok := v.(api.ChatResponse)
		if !ok {
			t.Fatalf("type %T", v)
		}
		if msg.Status != "prefill" || msg.Position != 40960 {
			t.Fatalf("status=%q position=%d", msg.Status, msg.Position)
		}
	default:
		t.Fatal("dropped the prefill heartbeat while the client was still reading")
	}
}

func TestPrefillStatusDoesNotBlockAfterCancel(t *testing.T) {
	ch := make(chan any)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	done := make(chan struct{})
	go func() {
		if !emitMLXPrefillStatus(ctx, ch, "gemma4:26b-optiq", 40960, 65975, "", false) {
			t.Errorf("prefill status was treated as a token")
		}
		writeChatStatus(ctx, ch, "gemma4:26b-optiq", "generating", "generating response", 0, 0)
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("prefill status blocked after the client left")
	}
}

func TestTerminalChunkDoesNotBlockAfterCancel(t *testing.T) {
	ch := make(chan any)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	done := make(chan struct{})
	go func() {
		deliverTerminalChunk(ctx, ch, streamErrorBody("client disconnected", 499, inferenceErrorExtra{}))
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("terminal send blocked after the client left")
	}
}

func TestTerminalChunkReachesAWaitingClient(t *testing.T) {
	ch := make(chan any, 1)
	deliverTerminalChunk(context.Background(), ch, streamErrorBody("runner exited", http.StatusInternalServerError, inferenceErrorExtra{}))
	select {
	case v := <-ch:
		msg, ok := v.(gin.H)
		if !ok {
			t.Fatalf("type %T", v)
		}
		if msg["done_reason"] != "error" {
			t.Fatalf("done_reason=%v", msg["done_reason"])
		}
	default:
		t.Fatal("dropped the error while the client was still reading")
	}
}

func TestStreamKeepaliveInterval(t *testing.T) {
	t.Setenv("OLLAMA_STREAM_KEEPALIVE_INTERVAL", "")
	if got := streamKeepaliveInterval(); got != defaultStreamKeepaliveInterval {
		t.Fatalf("default = %v want %v", got, defaultStreamKeepaliveInterval)
	}
	t.Setenv("OLLAMA_STREAM_KEEPALIVE_INTERVAL", "0")
	if got := streamKeepaliveInterval(); got != 0 {
		t.Fatalf("disabled = %v want 0", got)
	}
	t.Setenv("OLLAMA_STREAM_KEEPALIVE_INTERVAL", "30")
	if got := streamKeepaliveInterval(); got != 30*time.Second {
		t.Fatalf("override = %v want 30s", got)
	}
	t.Setenv("OLLAMA_STREAM_KEEPALIVE_INTERVAL", "bogus")
	if got := streamKeepaliveInterval(); got != defaultStreamKeepaliveInterval {
		t.Fatalf("invalid = %v want default %v", got, defaultStreamKeepaliveInterval)
	}
}
