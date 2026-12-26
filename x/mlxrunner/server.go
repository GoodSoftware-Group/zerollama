package mlxrunner

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"syscall"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/logutil"
	"github.com/ollama/ollama/x/internal/mlxthread"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/sample"
	"github.com/ollama/ollama/x/uma"
)

func Execute(args []string) error {
	slog.SetDefault(logutil.NewLogger(os.Stderr, envconfig.LogLevel()))

	var (
		modelName string
		port      int
	)

	flagSet := flag.NewFlagSet("mlxrunner", flag.ExitOnError)
	flagSet.StringVar(&modelName, "model", "", "Model name")
	flagSet.IntVar(&port, "port", 0, "Port to listen on")
	_ = flagSet.Bool("verbose", false, "Enable debug logging")
	flagSet.Parse(args)

	worker, err := mlxthread.Start("mlxrunner", func() error {
		if err := mlx.CheckInit(); err != nil {
			return fmt.Errorf("MLX not available: %w", err)
		}

		if mlx.GPUIsAvailable() {
			mlx.SetDefaultDeviceGPU()
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "gpu")
		} else {
			slog.Info("MLX engine initialized", "MLX version", mlx.Version(), "device", "cpu")
		}

		// Broker client only (machine-wide uma_daemon). Default auto when -tags uma.
		if err := uma.Acquire(); err != nil {
			return fmt.Errorf("uma broker: %w", err)
		}
		if uma.Active() {
			slog.Info("uma broker gate active for mlx.Eval", "sock", "/tmp/uma_daemon.sock")
		}

		return nil
	})
	if err != nil {
		return err
	}
	defer worker.Stop(context.Background(), func() {
		uma.Release()
		mlx.Sweep()
		mlx.ClearCache()
	})
	runnerCtx, cancelRunner := context.WithCancel(context.Background())
	defer cancelRunner()

	// Unload sends SIGTERM when the park HTTP call outlasts its wait.
	// Finish the MLX job already on the thread — that job is the quantize
	// and the file write — and exit. SIGKILL cannot be caught and drops
	// the prefix the next load would have resumed.
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGTERM)
	go func() {
		<-sigCh
		slog.Info("mlx runner SIGTERM; finishing the current job before exit")
		if err := finishMLXJob(worker, func() {
			uma.Release()
			mlx.Sweep()
			mlx.ClearCache()
		}); err != nil {
			slog.Warn("mlx runner stop", "error", err)
		}
		os.Exit(0)
	}()

	runner := Runner{
		Requests:      make(chan Request),
		EmbedRequests: make(chan EmbeddingRequest),
		mlxThread:     worker,
	}

	if err := worker.Do(context.Background(), func() error {
		return runner.Load(modelName)
	}); err != nil {
		return err
	}

	readMemory := func() (uint64, error) {
		return uint64(mlx.ActiveMemory() + mlx.CacheMemory()), nil
	}
	initialMemory, err := mlxthread.Call(context.Background(), worker, readMemory)
	if err != nil {
		return err
	}
	memoryCache := newStatusMemoryCache(
		runnerCtx,
		initialMemory,
		time.Now(),
		statusMemoryRefreshWait,
		func() (uint64, error) {
			return mlxthread.Call(runnerCtx, worker, readMemory)
		},
	)

	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/cache/park", func(w http.ResponseWriter, r *http.Request) {
		// Unload asks this process to exit after the call returns. Cancel
		// the completion that still holds the MLX thread so its pipeline
		// parks the prefix already computed, instead of this call waiting
		// out the rest of the prefill and then losing it. The call itself
		// is not tied to the client context: a timed-out unload must not
		// drop the write that is queued behind that completion.
		runner.cancelActive()
		result, err := mlxthread.Call(context.Background(), runner.mlxThread, func() (kvParkResult, error) {
			return runner.parkKV()
		})
		if err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if err := json.NewEncoder(w).Encode(result); err != nil {
			slog.Error("Failed to encode kv park response", "error", err)
		}
	})

	mux.HandleFunc("GET /v1/status", func(w http.ResponseWriter, r *http.Request) {
		tune, _ := LastRunTuneReport()
		if err := json.NewEncoder(w).Encode(statusResponse{
			Status:        0,
			Progress:      100,
			ContextLength: runner.contextLength,
			Memory:        memoryCache.Memory(),
			Knobs:         KnobSnapshot(),
			Tune:          tune,
		}); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
			return
		}
	})

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		switch r.Method {
		case "POST":
			fallthrough
		case "GET":
			if err := json.NewEncoder(w).Encode(map[string]any{
				"Success": true,
			}); err != nil {
				slog.Error("Failed to encode response", "error", err)
				http.Error(w, "Internal Server Error", http.StatusInternalServerError)
				return
			}
		case "DELETE":
			// TODO: cleanup model and cache
		}
	})

	mux.HandleFunc("POST /v1/completions", func(w http.ResponseWriter, r *http.Request) {
		// A 65k prefill emits a status once per chunk. Unbuffered, that
		// send waits until this handler finishes writing the previous
		// one. A client that has already stopped reading leaves the
		// write stuck, the MLX thread never reaches the checkpoint, and
		// the retry cold-prefills the session.
		request := Request{Responses: make(chan CompletionResponse, completionResponseBuffer)}

		if err := json.NewDecoder(r.Body).Decode(&request.CompletionRequest); err != nil {
			slog.Error("Failed to decode request", "error", err)
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}
		if len(request.CompletionRequest.Tokens) > 0 {
			request.Tokens = request.CompletionRequest.Tokens
		}

		request.Pipeline = runner.TextGenerationPipeline
		request.SamplerOpts = sample.Options{
			Temperature:      request.Options.Temperature,
			TopP:             request.Options.TopP,
			MinP:             request.Options.MinP,
			TypicalP:         request.Options.TypicalP,
			TopK:             request.Options.TopK,
			RepeatLastN:      request.Options.RepeatLastN,
			RepeatPenalty:    request.Options.RepeatPenalty,
			PresencePenalty:  request.Options.PresencePenalty,
			FrequencyPenalty: request.Options.FrequencyPenalty,
			Seed:             request.Options.Seed,
			UseSeed:          request.Options.Seed >= 0,
			Logprobs:         request.Logprobs,
			TopLogprobs:      request.TopLogprobs,
		}

		if err := runner.Prepare(&request); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		var cancel context.CancelFunc
		request.Ctx, cancel = context.WithCancel(r.Context())
		slot := &activeCancel{cancel: cancel}
		runner.trackActive(slot)
		accepted := false
		defer runner.untrackActive(slot)
		defer func() {
			// Cancel first so the pipeline stops the next chunk, then keep
			// reading until it closes the channel. Leaving this select while
			// a prefill status is blocked on the unbuffered send pins the
			// MLX thread. The retry then waits out the client timeout and
			// never resumes the prefix that chunk already computed.
			if !accepted {
				cancel()
				return
			}
			releaseCompletion(cancel, request.Responses)
		}()

		select {
		case <-r.Context().Done():
			return
		case runner.Requests <- request:
			accepted = true
		}

		w.Header().Set("Content-Type", "application/jsonl")
		w.WriteHeader(http.StatusOK)
		enc := json.NewEncoder(w)
		for {
			select {
			case <-r.Context().Done():
				return
			case response, ok := <-request.Responses:
				if !ok {
					return
				}

				if err := enc.Encode(response); err != nil {
					slog.Error("Failed to encode response", "error", err)
					return
				}

				if f, ok := w.(http.Flusher); ok {
					f.Flush()
				}
			}
		}
	})

	mux.HandleFunc("POST /v1/embeddings", runner.handleEmbed)

	mux.HandleFunc("POST /v1/score", runner.scoreHandler)

	mux.HandleFunc("POST /v1/tokenize", func(w http.ResponseWriter, r *http.Request) {
		var b bytes.Buffer
		if _, err := io.Copy(&b, r.Body); err != nil {
			slog.Error("Failed to read request body", "error", err)
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}

		tokens := runner.Tokenizer.Encode(b.String(), runner.Tokenizer.AddBOS())

		if err := json.NewEncoder(w).Encode(tokens); err != nil {
			slog.Error("Failed to encode response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
			return
		}
	})

	// The prompt chain decodes the token prefix the next splice will replay.
	// Without this, that cut is dropped and the retry prefills the session.
	mux.HandleFunc("POST /v1/detokenize", func(w http.ResponseWriter, r *http.Request) {
		if runner.Tokenizer == nil {
			http.Error(w, "tokenizer unavailable", http.StatusServiceUnavailable)
			return
		}
		var ids []int
		if err := json.NewDecoder(r.Body).Decode(&ids); err != nil {
			http.Error(w, "Bad Request", http.StatusBadRequest)
			return
		}
		conv := make([]int32, len(ids))
		for i, id := range ids {
			conv[i] = int32(id)
		}
		if err := json.NewEncoder(w).Encode(runner.Tokenizer.Decode(conv)); err != nil {
			slog.Error("Failed to encode detokenize response", "error", err)
			http.Error(w, "Internal Server Error", http.StatusInternalServerError)
		}
	})

	for source, target := range map[string]string{
		"GET /health":      "/v1/status",
		"POST /load":       "/v1/models",
		"POST /completion": "/v1/completions",
	} {
		mux.Handle(source, http.RedirectHandler(target, http.StatusPermanentRedirect))
	}

	return runner.Run("127.0.0.1", strconv.Itoa(port), http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		recorder := &statusRecorder{ResponseWriter: w, code: http.StatusOK}
		t := time.Now()
		mux.ServeHTTP(recorder, r)

		var level slog.Level
		switch {
		case recorder.code >= 500:
			level = slog.LevelError
		case recorder.code >= 400:
			level = slog.LevelWarn
		case recorder.code >= 300:
			return
		}

		slog.Log(r.Context(), level, "ServeHTTP", "method", r.Method, "path", r.URL.Path, "took", time.Since(t), "status", recorder.Status())
	}))
}

// completionResponseBuffer holds one status per prefill chunk of a 65k
// prompt, plus the terminal line, so the MLX thread can checkpoint
// without waiting for the HTTP write.
const completionResponseBuffer = 64

// releaseCompletion stops the pipeline and receives until it finishes.
// The completion channel is unbuffered. Returning from the handler while
// a send is in progress never unblocks that send, and the retry cannot
// resume the prefix.
func releaseCompletion(cancel context.CancelFunc, responses <-chan CompletionResponse) {
	if cancel != nil {
		cancel()
	}
	for range responses {
	}
}

type statusRecorder struct {
	http.ResponseWriter
	code int
}

func (w *statusRecorder) WriteHeader(code int) {
	w.code = code
	w.ResponseWriter.WriteHeader(code)
}

func (w *statusRecorder) Status() string {
	return strconv.Itoa(w.code) + " " + http.StatusText(w.code)
}

// finishMLXJob waits until the MLX thread's current job returns, then
// runs cleanup. The current job is the park write when unload races it.
func finishMLXJob(worker *mlxthread.Thread, cleanup func()) error {
	if worker == nil {
		if cleanup != nil {
			cleanup()
		}
		return nil
	}
	return worker.Stop(context.Background(), cleanup)
}

func (w *statusRecorder) Flush() {
	if f, ok := w.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}
