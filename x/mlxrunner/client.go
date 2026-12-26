package mlxrunner

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math/rand"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/x/imagegen"
	"github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/proctitle"
)

// Client wraps an MLX runner subprocess to implement llm.LlamaServer for LLM models.
type Client struct {
	port              int
	modelName         string
	contextLength     atomic.Int64
	softContextLength int // recommended limit to avoid poor performance
	memory            atomic.Uint64
	done              chan struct{}
	doneErr           error // valid after done is closed
	client            *http.Client
	status            *llm.StatusWriter
	mu                sync.Mutex
	cmd               *exec.Cmd
	closed            bool
	tokenizeCache     tokenizeCache
}

// NewClient prepares a new MLX runner client for LLM models.
// The subprocess is not started until Load() is called.
func NewClient(modelName string, softContextLength int) (*Client, error) {
	if err := imagegen.CheckPlatformSupport(); err != nil {
		return nil, err
	}

	c := &Client{
		modelName:         modelName,
		softContextLength: softContextLength,
		done:              make(chan struct{}),
		client:            http.DefaultClient,
	}

	modelManifest, err := manifest.LoadManifest(modelName)
	if err != nil {
		return nil, err
	}
	c.memory.Store(uint64(modelManifest.TotalTensorSize()))

	return c, nil
}

// WaitUntilRunning waits for the subprocess to be ready.
// Stall timeout (OLLAMA_LOAD_TIMEOUT) resets on subprocess stdout/stderr activity
// so cold MLX materialize of large models can exceed the default 5m wall clock
// without aborting a healthy load.
func (c *Client) WaitUntilRunning(ctx context.Context) error {
	stallTimeout := envconfig.LoadTimeout()
	lastActivity := time.Now()
	if c.status != nil {
		if t := c.status.LastWrite(); !t.IsZero() {
			lastActivity = t
		}
	}
	loadDeadline := lastActivity.Add(stallTimeout)
	ticker := time.NewTicker(100 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-c.done:
			if msg := c.status.LastError(); msg != "" {
				// Keep broker / jetsam keywords in the message so the scheduler can
				// classify HOLD_GPU and signal:killed as 503 (not model-missing).
				return fmt.Errorf("mlx runner failed: %s (exit: %v)", msg, c.doneErr)
			}
			if c.doneErr != nil {
				return fmt.Errorf("mlx runner exited unexpectedly: %w", c.doneErr)
			}
			return errors.New("mlx runner exited unexpectedly")
		case <-ticker.C:
			if c.status != nil {
				if t := c.status.LastWrite(); t.After(lastActivity) {
					lastActivity = t
					loadDeadline = lastActivity.Add(stallTimeout)
				}
			}
			if time.Now().After(loadDeadline) {
				if msg := c.status.LastError(); msg != "" {
					return fmt.Errorf("timeout waiting for mlx runner: %s", msg)
				}
				return errors.New("timeout waiting for mlx runner to start")
			}
			if err := c.Ping(ctx); err == nil {
				slog.Info("mlx runner is ready", "port", c.port)
				return nil
			}
		}
	}
}

type CompletionRequest struct {
	Prompt          string          `json:"prompt"`
	Tokens          []int32         `json:"tokens,omitempty"`
	PromptCacheKey  string          `json:"prompt_cache_key,omitempty"`
	CacheReset      bool            `json:"cache_reset,omitempty"`
	PromptStableLen int             `json:"prompt_stable_len,omitempty"`
	Options         api.Options     `json:"options"`
	Logprobs        bool            `json:"logprobs,omitempty"`
	TopLogprobs     int             `json:"top_logprobs,omitempty"`
	Format          json.RawMessage `json:"format,omitempty"`
	Grammar         string          `json:"grammar,omitempty"`
	EnablePLD       *bool           `json:"enable_pld,omitempty"`
	EnableMTP       *bool           `json:"enable_mtp,omitempty"`
}

type CompletionResponse struct {
	Content          string `json:"content,omitempty"`
	Done             bool   `json:"done,omitempty"`
	DoneReason       int    `json:"done_reason,omitempty"`
	FinishDetails    string `json:"finish_details,omitempty"`
	StopSequence     string `json:"stop_sequence,omitempty"`
	StopKind         string `json:"stop_kind,omitempty"`
	PrefillProcessed int    `json:"prefill_processed,omitempty"`
	PrefillTotal     int    `json:"prefill_total,omitempty"`

	PromptEvalCount       int
	PromptEvalCachedCount int `json:"prompt_eval_cached_count,omitempty"`
	PromptEvalDuration    time.Duration
	EvalCount             int
	EvalDuration          time.Duration

	// Tokens is prompt+generated ids on the final Done chunk (F0686). Prefer
	// this over re-tokenizing prompt+response text for context freezes.
	Tokens []int32 `json:"tokens,omitempty"`

	Logprobs []llm.Logprob

	Error *api.StatusError `json:"error,omitempty"`
}

// Close terminates the subprocess. Load abort uses this and does not wait
// for a park: the process has not served a session yet.
func (c *Client) Close() error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.cmd != nil && c.cmd.Process != nil {
		slog.Info("stopping mlx runner subprocess", "pid", c.cmd.Process.Pid)
		// Wait until reaped before the scheduler starts the next load
		// (upstream f09d55d0).
		c.cmd.Process.Kill()
		<-c.done
		c.cmd = nil
	}
	return nil
}

// CloseAfterJob asks the runner to finish the MLX job it is in — the park
// write, when unload lost the HTTP wait — and exits. SIGKILL is the fallback
// if that job never returns.
func (c *Client) CloseAfterJob(grace time.Duration) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.closed = true
	if c.cmd == nil || c.cmd.Process == nil {
		return nil
	}
	slog.Info("stopping mlx runner after the current job", "pid", c.cmd.Process.Pid)
	signalAndWait(c.cmd.Process, c.done, grace)
	c.cmd = nil
	return nil
}

// signalAndWait delivers SIGTERM and waits for the process to exit. The
// runner catches SIGTERM and lets the current MLX job return first, so a
// park that is still quantizing lands on disk. grace is how long that job
// may run before SIGKILL.
func signalAndWait(proc *os.Process, done <-chan struct{}, grace time.Duration) {
	if proc == nil {
		return
	}
	if grace <= 0 {
		grace = KVParkWait
	}
	if err := proc.Signal(syscall.SIGTERM); err != nil {
		_ = proc.Kill()
		if done != nil {
			<-done
		}
		return
	}
	timer := time.NewTimer(grace)
	defer timer.Stop()
	select {
	case <-done:
	case <-timer.C:
		slog.Warn("mlx runner did not exit after SIGTERM; killing", "pid", proc.Pid)
		_ = proc.Kill()
		if done != nil {
			<-done
		}
	}
}

// requestGrammar returns the structural tag the runner decodes under: the
// API's format as a json_schema tag, behind the free thinking the response
// begins with when there is any.
func requestGrammar(req llm.CompletionRequest) json.RawMessage {
	schema := req.Format
	switch string(schema) {
	case ``, `null`, `""`:
		return nil
	case `"json"`:
		// The API documents "json" as producing a JSON object.
		schema = json.RawMessage(`{"type":"object"}`)
	}
	format := `{"type":"json_schema","json_schema":` + string(schema) + `}`
	if len(req.ThinkingClose) > 0 {
		excludes := make([]string, len(req.ThinkingClose))
		closings := make([]string, len(req.ThinkingClose))
		for i, closing := range req.ThinkingClose {
			excludes[i] = jsonString(closing)
			closings[i] = `{"type":"const_string","value":` + excludes[i] + `}`
		}
		closing := closings[0]
		if len(closings) > 1 {
			closing = `{"type":"or","elements":[` + strings.Join(closings, ",") + `]}`
		}
		// The tail is optional so EOS stays legal mid-thinking.
		format = `{"type":"sequence","elements":[{"type":"any_text","excludes":[` + strings.Join(excludes, ",") + `]},` +
			`{"type":"optional","content":{"type":"sequence","elements":[` + closing + `,` + format + `]}}]}`
	}
	return json.RawMessage(`{"type":"structural_tag","format":` + format + `}`)
}

// jsonString quotes s without escaping the HTML characters tags carry.
func jsonString(s string) string {
	var b strings.Builder
	enc := json.NewEncoder(&b)
	enc.SetEscapeHTML(false)
	_ = enc.Encode(s)
	return strings.TrimSuffix(b.String(), "\n")
}

// Completion implements llm.LlamaServer.
func (c *Client) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	creq := CompletionRequest{
		Prompt:          req.Prompt,
		PromptCacheKey:  strings.TrimSpace(req.PromptCacheKey),
		CacheReset:      req.CacheReset,
		PromptStableLen: req.PromptStableLen,
		Logprobs:        req.Logprobs,
		TopLogprobs:     req.TopLogprobs,
		Format:          requestGrammar(req),
		Grammar:         req.Grammar,
		EnablePLD:       req.EnablePLD,
		EnableMTP:       req.EnableMTP,
	}
	if req.Options != nil {
		creq.Options = *req.Options
	}
	if len(req.PromptTokens) > 0 {
		creq.Tokens = make([]int32, len(req.PromptTokens))
		for i, t := range req.PromptTokens {
			creq.Tokens[i] = int32(t)
		}
	}

	body, err := json.Marshal(creq)
	if err != nil {
		return err
	}

	httpURL := fmt.Sprintf("http://127.0.0.1:%d/v1/completions", c.port)
	httpReq, err := http.NewRequestWithContext(ctx, "POST", httpURL, strings.NewReader(string(body)))
	if err != nil {
		return err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(httpReq)
	if err != nil {
		return wrapRunnerErr(ctx, err, c.status)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		respBody, _ := io.ReadAll(resp.Body)
		return api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: strings.TrimSpace(string(respBody))}
	}

	decoder := json.NewDecoder(resp.Body)
	sawDone := false
	for {
		var raw CompletionResponse
		if err := decoder.Decode(&raw); err != nil {
			if errors.Is(err, io.EOF) {
				return completionEndedErr(sawDone, ctx)
			}
			return wrapRunnerErr(ctx, err, c.status)
		}

		if raw.Error != nil {
			return *raw.Error
		}

		cresp := llm.CompletionResponse{
			Content:               raw.Content,
			Done:                  raw.Done,
			DoneReason:            llm.DoneReason(raw.DoneReason),
			FinishDetails:         raw.FinishDetails,
			StopSequence:          raw.StopSequence,
			StopKind:              raw.StopKind,
			PromptEvalCount:       raw.PromptEvalCount,
			PromptEvalCachedCount: raw.PromptEvalCachedCount,
			PromptEvalDuration:    raw.PromptEvalDuration,
			EvalCount:             raw.EvalCount,
			EvalDuration:          raw.EvalDuration,
			Logprobs:              raw.Logprobs,
		}
		if len(raw.Tokens) > 0 {
			cresp.Tokens = make([]int, len(raw.Tokens))
			for i, t := range raw.Tokens {
				cresp.Tokens[i] = int(t)
			}
		}
		if raw.PrefillProcessed > 0 || raw.PrefillTotal > 0 {
			cresp.PrefillProcessed = raw.PrefillProcessed
			cresp.PrefillTotal = raw.PrefillTotal
		}

		fn(cresp)
		if cresp.Done {
			sawDone = true
			return nil
		}
	}
}

// completionEndedErr is the result of a completion stream that closed.
// A done chunk is success. Closing without one used to return nil, and the
// chat handler then had nothing to send: Hermes recorded an empty reply
// instead of retrying the prefix this prefill had already computed.
func completionEndedErr(sawDone bool, ctx context.Context) error {
	if sawDone {
		return nil
	}
	if ctx != nil && ctx.Err() != nil {
		return ctx.Err()
	}
	return errors.New("mlx completion ended before done")
}

func wrapRunnerErr(ctx context.Context, err error, status *llm.StatusWriter) error {
	if err == nil {
		return nil
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return ctxErr
	}
	if errMsg := status.LastError(); errMsg != "" {
		return fmt.Errorf("mlx runner failed: %s", errMsg)
	}
	return err
}

func (c *Client) Chat(ctx context.Context, req llm.ChatRequest, fn func(llm.ChatResponse)) error {
	return errors.New("MLX runner does not support native llama-server chat")
}

func (c *Client) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", errors.New("MLX runner does not support native llama-server chat templates")
}

func (c *Client) ContextLength() int {
	return int(c.contextLength.Load())
}

func (c *Client) reportedContextLength(modelContextLength int) int {
	c.mu.Lock()
	soft := c.softContextLength
	c.mu.Unlock()
	if soft > 0 && (modelContextLength == 0 || soft < modelContextLength) {
		return soft
	}
	return modelContextLength
}

// GrowNumCtx raises the scheduler's soft context cap in place.
// MLX KV grows with the prompt up to the model max; num_ctx is not a
// preallocated buffer, so a larger request must not kill the process.
func (c *Client) GrowNumCtx(_ context.Context, n int) error {
	if c == nil || n <= 0 {
		return fmt.Errorf("GrowNumCtx: n_ctx must be > 0")
	}
	c.mu.Lock()
	if n > c.softContextLength {
		c.softContextLength = n
	}
	c.mu.Unlock()
	for {
		cur := c.contextLength.Load()
		if int64(n) <= cur {
			return nil
		}
		if c.contextLength.CompareAndSwap(cur, int64(n)) {
			return nil
		}
	}
}

// ParkKV asks the runner to write the live session KV before this process is
// killed. A dead runner or a disabled park is not an error: unload still proceeds.
func (c *Client) ParkKV(ctx context.Context) error {
	if c == nil || c.port == 0 || !mlxKVParkEnabled() {
		return nil
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/cache/park", c.port), nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("mlx kv park: %s", strings.TrimSpace(string(body)))
	}
	var result kvParkResult
	if err := json.Unmarshal(body, &result); err == nil && !result.Parked && result.Reason != "" && result.Reason != "disabled" && result.Reason != "no session" && result.Reason != "already parked" {
		slog.Info("mlx kv park skipped", "reason", result.Reason, "port", c.port)
	}
	return nil
}

// Detokenize implements llm.LlamaServer. The prompt chain uses it to name
// the token prefix the next splice replays. An error there leaves the park
// at the previous boundary, and the retry prefills the rest of the session.
func (c *Client) Detokenize(ctx context.Context, tokens []int) (string, error) {
	if c == nil || c.client == nil {
		return "", errors.New("not supported")
	}
	body, err := json.Marshal(tokens)
	if err != nil {
		return "", err
	}
	req, err := http.NewRequestWithContext(ctx, "POST", fmt.Sprintf("http://127.0.0.1:%d/v1/detokenize", c.port), bytes.NewReader(body))
	if err != nil {
		return "", err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		msg, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("mlx detokenize: %s", strings.TrimSpace(string(msg)))
	}
	var text string
	if err := json.NewDecoder(resp.Body).Decode(&text); err != nil {
		return "", err
	}
	return text, nil
}

// Embedding implements llm.LlamaServer.
func (c *Client) Embedding(ctx context.Context, input string) ([]float32, int, error) {
	return c.embed(ctx, embedWireRequest{Content: input})
}

// EmbedWithMedia embeds a single text input with media blobs alongside.
func (c *Client) EmbedWithMedia(ctx context.Context, input string, media [][]byte) ([]float32, int, error) {
	if len(media) == 0 {
		return c.Embedding(ctx, input)
	}
	wire := embedWireRequest{Content: input, Media: make([]string, len(media))}
	for i, blob := range media {
		wire.Media[i] = base64.StdEncoding.EncodeToString(blob)
	}
	return c.embed(ctx, wire)
}

func (c *Client) embed(ctx context.Context, wire embedWireRequest) ([]float32, int, error) {
	var buf bytes.Buffer
	if err := json.NewEncoder(&buf).Encode(wire); err != nil {
		return nil, 0, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost,
		fmt.Sprintf("http://127.0.0.1:%d/v1/embeddings", c.port), &buf)
	if err != nil {
		return nil, 0, err
	}
	req.Header.Set("Content-Type", "application/json")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, 0, err
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		body, _ := io.ReadAll(resp.Body)
		return nil, 0, api.StatusError{
			StatusCode:   resp.StatusCode,
			ErrorMessage: strings.TrimSpace(string(body)),
		}
	}

	var er embedWireResponse
	if err := json.NewDecoder(resp.Body).Decode(&er); err != nil {
		return nil, 0, err
	}
	return er.Embedding, er.PromptEvalCount, nil
}

// GetDeviceInfos implements llm.LlamaServer.
func (c *Client) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo {
	return nil
}

// GetPort implements llm.LlamaServer.
func (c *Client) GetPort() int {
	return c.port
}

// HasExited implements llm.LlamaServer.
func (c *Client) HasExited() bool {
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// ExitError returns the subprocess wait error after exit.
func (c *Client) ExitError() error {
	select {
	case <-c.done:
		return c.doneErr
	default:
		return nil
	}
}

// LastStatusError returns the last stderr/stdout status line from the subprocess.
func (c *Client) LastStatusError() string {
	if c.status == nil {
		return ""
	}
	return c.status.LastError()
}

// Load checks whether the model fits in GPU memory and starts the subprocess.
func (c *Client) Load(ctx context.Context, systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if len(gpus) > 0 {
		modelSize := c.memory.Load()
		// We currently only use the first GPU with MLX
		available := gpus[0].FreeMemory
		// While other runners are loaded (requireFull eviction path), bound by
		// system free memory on UMA so we do not ignore other apps' footprint
		// (upstream 1548f78c). First loads keep the working-set figure alone.
		if requireFull && gpus[0].Integrated && systemInfo.FreeMemory > 0 && systemInfo.FreeMemory < available {
			available = systemInfo.FreeMemory
		}
		overhead := gpus[0].MinimumMemory() + envconfig.GpuOverhead()
		if available > overhead {
			available -= overhead
		} else {
			available = 0
		}

		if modelSize > available {
			if requireFull {
				return nil, llm.ErrLoadRequiredFull
			}
			return nil, fmt.Errorf("model requires %s but only %s are available (after %s overhead)", format.HumanBytes2(modelSize), format.HumanBytes2(available), format.HumanBytes2(overhead))
		}
	}

	// Find a free port
	port := 0
	if a, err := net.ResolveTCPAddr("tcp", "localhost:0"); err == nil {
		if l, err := net.ListenTCP("tcp", a); err == nil {
			port = l.Addr().(*net.TCPAddr).Port
			l.Close()
		}
	}
	if port == 0 {
		port = rand.Intn(65535-49152) + 49152
	}
	c.port = port

	// Get the current executable path
	exe, err := os.Executable()
	if err != nil {
		return nil, fmt.Errorf("unable to lookup executable path: %w", err)
	}
	if eval, err := filepath.EvalSymlinks(exe); err == nil {
		exe = eval
	}

	// Spawn subprocess: ollama runner --mlx-engine --model <name> --port <port>
	cmd := exec.Command(exe, "runner", "--mlx-engine", "--model", c.modelName, "--port", strconv.Itoa(port))
	proctitle.SetRunnerArgv0(cmd)
	cmd.Env = os.Environ()

	// Keep Metal weights resident between requests (upstream #18807; MLX tip a59cc231).
	if runtime.GOOS == "darwin" {
		if _, ok := os.LookupEnv("MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS"); !ok {
			setEnv(cmd, "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS", "1000")
		}
	}

	// Set library path environment variable for MLX libraries
	// Linux: LD_LIBRARY_PATH, macOS: DYLD_LIBRARY_PATH, Windows: PATH
	var libPathEnvVar string
	switch runtime.GOOS {
	case "linux":
		libPathEnvVar = "LD_LIBRARY_PATH"
	case "darwin":
		libPathEnvVar = "DYLD_LIBRARY_PATH"
	case "windows":
		libPathEnvVar = "PATH"
	}

	if libPathEnvVar != "" {
		libraryPaths := []string{ml.LibOllamaPath}
		if mlxDirs, err := filepath.Glob(filepath.Join(ml.LibOllamaPath, "mlx_*")); err == nil {
			libraryPaths = append(libraryPaths, mlxDirs...)
		}

		if existingPath, ok := os.LookupEnv(libPathEnvVar); ok {
			libraryPaths = append(libraryPaths, filepath.SplitList(existingPath)...)
		}

		pathEnvVal := strings.Join(libraryPaths, string(filepath.ListSeparator))

		found := false
		for i := range cmd.Env {
			envName := cmd.Env[i]
			if runtime.GOOS == "windows" {
				envName = strings.ToUpper(envName)
			}
			if strings.HasPrefix(envName, libPathEnvVar+"=") {
				cmd.Env[i] = libPathEnvVar + "=" + pathEnvVal
				found = true
				break
			}
		}
		if !found {
			cmd.Env = append(cmd.Env, libPathEnvVar+"="+pathEnvVal)
		}
		slog.Debug("mlx subprocess library path", libPathEnvVar, pathEnvVal)
	}

	// Point MLX's JIT compiler at our bundled CUDA runtime headers.
	// MLX resolves headers via $CUDA_PATH/include/*.h (and checks CUDA_HOME first).
	// Always use bundled headers to avoid version mismatches with any
	// system-installed CUDA toolkit.
	if mlxDirs, err := filepath.Glob(filepath.Join(ml.LibOllamaPath, "mlx_cuda_*")); err == nil {
		for _, d := range mlxDirs {
			if _, err := os.Stat(filepath.Join(d, "include")); err == nil {
				setEnv(cmd, "CUDA_PATH", d)
				setEnv(cmd, "CUDA_HOME", d)
				slog.Debug("mlx subprocess CUDA headers", "CUDA_PATH", d)
				break
			}
		}
	}

	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil, errors.New("mlx runner client is closed")
	}

	status := llm.NewStatusWriter(os.Stderr)
	c.status = status
	// os/exec serializes Write calls when shared, which keeps the status writer
	// from seeing concurrent stdout/stderr fragments.
	cmd.Stdout = status
	cmd.Stderr = status
	llm.ApplyParentDeath(cmd)

	slog.Info("starting mlx runner subprocess", "model", c.modelName, "port", c.port)
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start mlx runner: %w", err)
	}
	c.cmd = cmd

	// Reap subprocess when it exits
	go func() {
		pid := cmd.Process.Pid
		c.doneErr = cmd.Wait()
		if c.doneErr != nil {
			attrs := []any{"error", c.doneErr, "exit", llm.ExitStatusFromError(c.doneErr), "pid", pid, "model", c.modelName, "port", c.port}
			if msg := status.LastError(); msg != "" {
				attrs = append(attrs, "status", msg)
			}
			slog.Error("mlx runner subprocess exited", attrs...)
		}
		close(c.done)
	}()

	return nil, nil
}

// ModelPath implements llm.LlamaServer.
func (c *Client) ModelPath() string {
	return c.modelName
}

// Exited reports that the runner subprocess has already been reaped.
// The scheduler must not hand this client to a request: tokenize dials
// the closed port and the chat returns 500 before it can resume a park.
func (c *Client) Exited() bool {
	if c == nil || c.done == nil {
		return false
	}
	select {
	case <-c.done:
		return true
	default:
		return false
	}
}

// Pid implements llm.LlamaServer.
func (c *Client) Pid() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.cmd != nil && c.cmd.Process != nil {
		return c.cmd.Process.Pid
	}
	return -1
}

type statusResponse struct {
	Status        int
	Progress      int
	ContextLength int
	Memory        uint64
	Knobs         []Knob `json:"Knobs,omitempty"`
	Tune          string `json:"Tune,omitempty"`
}

// Ping implements llm.LlamaServer.
func (c *Client) Ping(ctx context.Context) error {
	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/status", c.port)
	req, err := http.NewRequestWithContext(ctx, "GET", reqURL, nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("health check failed: %d", resp.StatusCode)
	}

	var status statusResponse
	if err := json.NewDecoder(resp.Body).Decode(&status); err != nil {
		return err
	}

	c.contextLength.Store(int64(c.reportedContextLength(status.ContextLength)))
	c.memory.Store(status.Memory)

	return nil
}

// Tokenize implements llm.LlamaServer.
func (c *Client) Tokenize(ctx context.Context, content string) ([]int, error) {
	if tokens, ok := c.tokenizeCache.lookup(content); ok {
		return tokens, nil
	}

	reqURL := fmt.Sprintf("http://127.0.0.1:%d/v1/tokenize", c.port)
	req, err := http.NewRequestWithContext(ctx, "POST", reqURL, strings.NewReader(content))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "text/plain")

	resp, err := c.client.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	var tokens []int
	if err := json.NewDecoder(resp.Body).Decode(&tokens); err != nil {
		return nil, err
	}

	c.tokenizeCache.remember(content, tokens)
	return tokens, nil
}

func (c *Client) currentMemory() uint64 {
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	c.Ping(ctx) //nolint:errcheck
	return c.memory.Load()
}

// MemorySize implements llm.LlamaServer.
func (c *Client) MemorySize() (total, vram uint64) {
	mem := c.currentMemory()
	return mem, mem
}

// VRAMByGPU implements llm.LlamaServer.
func (c *Client) VRAMByGPU(id ml.DeviceID) uint64 {
	return c.currentMemory()
}

var _ llm.LlamaServer = (*Client)(nil)

// setEnv sets or replaces an environment variable in cmd.Env.
func setEnv(cmd *exec.Cmd, key, value string) {
	entry := key + "=" + value
	prefix := strings.ToUpper(key + "=")
	for i, e := range cmd.Env {
		if strings.HasPrefix(strings.ToUpper(e), prefix) {
			cmd.Env[i] = entry
			return
		}
	}
	cmd.Env = append(cmd.Env, entry)
}
