package server

// SSE keepalive during long MLX load + prefill.
// Why: agent HTTP clients (Mercury / Odysseus empty-stream guards) abort when no
// SSE data: frames arrive for ~60s–5m. Cold MLX weight materialize and long
// prefill both exceed that before first token. mlx-serve beats the socket on 5s
// byte-silence; we match that default. beginChatStream must run before
// scheduleRunner so keepalives cover WaitUntilRunning, not only decode.

import (
	"context"
	"log/slog"
	"net/http"
	"os"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/gin-gonic/gin"
)

const defaultStreamKeepaliveInterval = 5 * time.Second

func streamKeepaliveInterval() time.Duration {
	raw := os.Getenv("OLLAMA_STREAM_KEEPALIVE_INTERVAL")
	if raw == "" {
		return defaultStreamKeepaliveInterval
	}
	if raw == "0" || raw == "off" || raw == "false" {
		return 0
	}
	sec, err := strconv.Atoi(raw)
	if err != nil || sec <= 0 {
		if raw != "" {
			slog.Warn("invalid stream keepalive interval; using default",
				"key", "OLLAMA_STREAM_KEEPALIVE_INTERVAL",
				"value", raw,
				"default_sec", int(defaultStreamKeepaliveInterval/time.Second),
			)
		}
		return defaultStreamKeepaliveInterval
	}
	return time.Duration(sec) * time.Second
}

// chatStreamSession streams NDJSON/SSE to the client while inference runs.
// Keepalive status chunks are emitted until StopKeepalive (typically first token).
type chatStreamSession struct {
	ch              chan any
	cancelKeepalive context.CancelFunc
	wg              sync.WaitGroup
	keepaliveWg     sync.WaitGroup
}

func beginChatStream(c *gin.Context, ch chan any, model string) *chatStreamSession {
	sess := &chatStreamSession{ch: ch}
	sess.wg.Add(1)
	go func() {
		defer sess.wg.Done()
		streamResponse(c, ch)
	}()

	if interval := streamKeepaliveInterval(); interval > 0 {
		ctx, cancel := context.WithCancel(c.Request.Context())
		sess.cancelKeepalive = cancel
		sess.keepaliveWg.Add(1)
		go func() {
			defer sess.keepaliveWg.Done()
			runChatStreamKeepalive(ctx, ch, model, interval)
		}()
	}
	return sess
}

func runChatStreamKeepalive(ctx context.Context, ch chan<- any, model string, interval time.Duration) {
	// The first byte has to go out now. A ticker that waits the full
	// interval leaves the socket silent, and Hermes treats that silence
	// as a dead request.
	if !deliverStreamChunk(ctx, ch, chatStatusChunk(model, "keepalive", "processing", 0, 0)) {
		return
	}
	ticker := time.NewTicker(interval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			if !deliverStreamChunk(ctx, ch, chatStatusChunk(model, "keepalive", "processing", 0, 0)) {
				return
			}
		}
	}
}

// deliverStreamChunk sends v unless the client is already gone. A blocking
// send after the reader has exited never returns, StopKeepalive waits on
// that goroutine, and the terminal error chunk is never written.
func deliverStreamChunk(ctx context.Context, ch chan<- any, v any) bool {
	if ch == nil {
		return false
	}
	if ctx == nil {
		ch <- v
		return true
	}
	select {
	case <-ctx.Done():
		return false
	case ch <- v:
		return true
	}
}

// deliverTerminalChunk sends the final error chunk. Once the client is gone
// it does not block: a full keepalive buffer has no reader, and close(ch)
// has to run so the handler can finish.
func deliverTerminalChunk(ctx context.Context, ch chan<- any, v any) {
	if ch == nil {
		return
	}
	if ctx == nil {
		ch <- v
		return
	}
	select {
	case ch <- v:
		return
	case <-ctx.Done():
	}
	select {
	case ch <- v:
	default:
	}
}

func (s *chatStreamSession) StopKeepalive() {
	if s.cancelKeepalive != nil {
		s.cancelKeepalive()
		s.cancelKeepalive = nil
		s.keepaliveWg.Wait()
	}
}

func (s *chatStreamSession) Wait() {
	s.wg.Wait()
}

// missingDoneStreamError is the terminal chunk when a stream ends without a
// completion done line. A stop finish with an empty assistant body is what
// Hermes records as a successful reply that said nothing.
func missingDoneStreamError(clientErr error) (string, int) {
	if isContextCanceled(clientErr) {
		return "client disconnected", 499
	}
	return "model produced no completion", http.StatusInternalServerError
}

// streamErrorBody is the only terminal chunk for a failed stream.
// done_reason is "error", never "stop", so a client that only watches the
// finish reason does not record an empty assistant message.
func streamErrorBody(errMsg string, status int, extra inferenceErrorExtra) gin.H {
	body := inferenceErrorMap(errMsg, status, extra)
	body["done"] = true
	body["done_reason"] = "error"
	return body
}

func enqueueChatStreamError(ch chan<- any, model string, sentDone *bool, errMsg string, status int) {
	enqueueChatStreamErrorExtra(nil, ch, model, sentDone, errMsg, status, inferenceErrorExtra{})
}

func enqueueChatStreamErrorExtra(ctx context.Context, ch chan<- any, model string, sentDone *bool, errMsg string, status int, extra inferenceErrorExtra) {
	if ch == nil {
		return
	}
	if sentDone != nil && !*sentDone {
		// Do not emit a stop finish. OpenAI middleware turns that chunk into
		// finish_reason=stop plus [DONE], and Hermes treats the empty body as
		// a successful reply before it reads the error line.
		*sentDone = true
	}
	if extra.Cause == "" && isHostUnstableError(errMsg) {
		extra.Cause = causeHostUnstable
		metricsIncRunnerCrash()
		metricsIncRequestResult("host_unstable")
	} else if extra.Cause == causeHostUnstable {
		metricsIncRunnerCrash()
		metricsIncRequestResult("host_unstable")
	} else {
		metricsIncRequestResult("error")
	}
	deliverTerminalChunk(ctx, ch, streamErrorBody(errMsg, status, extra))
}

func enqueueGenerateStreamError(ch chan<- any, model string, sentDone *bool, errMsg string, status int) {
	enqueueGenerateStreamErrorExtra(nil, ch, model, sentDone, errMsg, status, inferenceErrorExtra{})
}

func enqueueGenerateStreamErrorExtra(ctx context.Context, ch chan<- any, model string, sentDone *bool, errMsg string, status int, extra inferenceErrorExtra) {
	if ch == nil {
		return
	}
	if sentDone != nil && !*sentDone {
		*sentDone = true
	}
	if extra.Cause == "" && isHostUnstableError(errMsg) {
		extra.Cause = causeHostUnstable
		metricsIncRunnerCrash()
		metricsIncRequestResult("host_unstable")
	} else if extra.Cause == causeHostUnstable {
		metricsIncRunnerCrash()
		metricsIncRequestResult("host_unstable")
	} else {
		metricsIncRequestResult("error")
	}
	deliverTerminalChunk(ctx, ch, streamErrorBody(errMsg, status, extra))
}

func requestContext(c *gin.Context) context.Context {
	if c == nil || c.Request == nil {
		return nil
	}
	return c.Request.Context()
}

// finishChatWithError is the terminal chunk for a chat turn that produced no
// completion. The access log records done_reason=error so a HOLD_GPU wait is
// not later read as a successful empty stop.
func finishChatWithError(c *gin.Context, ch chan<- any, model string, sentDone *bool, errMsg string, status int, extra inferenceErrorExtra) {
	if c != nil && (sentDone == nil || !*sentDone) {
		recordInferenceCompletion(c, "error", 0, 0, 0)
	}
	enqueueChatStreamErrorExtra(requestContext(c), ch, model, sentDone, errMsg, status, extra)
}

func finishGenerateWithError(c *gin.Context, ch chan<- any, model string, sentDone *bool, errMsg string, status int, extra inferenceErrorExtra) {
	if c != nil && (sentDone == nil || !*sentDone) {
		recordInferenceCompletion(c, "error", 0, 0, 0)
	}
	enqueueGenerateStreamErrorExtra(requestContext(c), ch, model, sentDone, errMsg, status, extra)
}

func abortChatStream(sess *chatStreamSession, ch chan any, model, errMsg string) {
	abortChatStreamExtra(nil, sess, ch, model, errMsg, 0, inferenceErrorExtra{})
}

func abortChatStreamExtra(ctx context.Context, sess *chatStreamSession, ch chan any, model, errMsg string, status int, extra inferenceErrorExtra) {
	if sess == nil {
		return
	}
	sess.StopKeepalive()
	if ch != nil && errMsg != "" {
		// Keepalives already committed HTTP 200. An empty done_reason=stop
		// chunk becomes finish_reason=stop + [DONE] on /v1, which Hermes
		// records as "no reply" and never reads the following error line.
		if extra.Cause == "" && isHostUnstableError(errMsg) {
			extra.Cause = causeHostUnstable
			metricsIncRunnerCrash()
			metricsIncRequestResult("host_unstable")
		} else if extra.Cause == "" && !isBenignStreamAbort(errMsg) {
			metricsIncRequestResult("error")
		}
		if status == http.StatusServiceUnavailable && extra.RetryAfter == 0 {
			extra.RetryAfter = defaultBusyRetryAfterSec
		}
		deliverTerminalChunk(ctx, ch, streamErrorBody(errMsg, status, extra))
	}
	close(ch)
	sess.Wait()
}

func isBenignStreamAbort(errMsg string) bool {
	lower := strings.ToLower(errMsg)
	return strings.Contains(lower, "context canceled") ||
		strings.Contains(lower, "request canceled") ||
		strings.Contains(lower, "client disconnected")
}

// abortStreamingJSON ends a streaming response with an error, or writes JSON when not streaming.
func abortStreamingJSON(c *gin.Context, sess *chatStreamSession, ch chan any, model string, status int, errMsg string) {
	abortStreamingJSONExtra(c, sess, ch, model, status, errMsg, inferenceErrorExtra{})
}

func abortStreamingJSONExtra(c *gin.Context, sess *chatStreamSession, ch chan any, model string, status int, errMsg string, extra inferenceErrorExtra) {
	if sess != nil && ch != nil {
		recordInferenceCompletion(c, "error", 0, 0, 0)
		abortChatStreamExtra(requestContext(c), sess, ch, model, errMsg, status, extra)
		return
	}
	if extra.Cause == "" && isHostUnstableError(errMsg) {
		extra.Cause = causeHostUnstable
	}
	if status == http.StatusServiceUnavailable && extra.RetryAfter == 0 {
		extra.RetryAfter = defaultBusyRetryAfterSec
		c.Header("Retry-After", strconv.Itoa(defaultBusyRetryAfterSec))
	}
	c.JSON(status, inferenceErrorMap(errMsg, 0, extra))
}
