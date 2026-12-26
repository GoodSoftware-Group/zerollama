package server

import (
	"bytes"
	"context"
	"errors"
	"log/slog"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/require"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/ml"
	"github.com/ollama/ollama/server/remotestore"
)

func TestInFlightLoadIsNotExpired(t *testing.T) {
	s := InitScheduler(t.Context())
	loadDone := make(chan struct{})
	m := &Model{ModelPath: "/tmp/in-flight.gguf"}
	runner := &runnerRef{
		model:     m,
		modelPath: m.ModelPath,
		modelKey:  schedulerModelKey(m),
		loading:   true,
		loadDone:  loadDone,
		Options:   &api.Options{},
	}
	reqCtx, cancel := context.WithCancel(t.Context())
	defer cancel()
	req := &LlmRequest{ctx: reqCtx, model: m, errCh: make(chan error, 1)}

	if !s.deferToInFlightLoad(t.Context(), req, runner) {
		t.Fatal("in-flight load must keep the process")
	}
	if s.pending.Len() != 0 {
		t.Fatal("request requeued before the load finished")
	}
	select {
	case <-s.expiredCh:
		t.Fatal("expired a runner the load still owns")
	default:
	}

	close(loadDone)
	deadline := time.Now().Add(2 * time.Second)
	for s.pending.Len() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("request was not requeued after the load finished")
		}
		time.Sleep(5 * time.Millisecond)
	}
	select {
	case <-s.expiredCh:
		t.Fatal("finishing the load expired the runner")
	default:
	}
}

func TestMain(m *testing.M) {
	// Why default no-cloud in tests: dev boxes with ELIZACLOUD_API_KEY merge live catalog
	// into ListHandler and break tests that expect a small, deterministic model count.
	if os.Getenv("OLLAMA_NO_CLOUD") == "" {
		_ = os.Setenv("OLLAMA_NO_CLOUD", "true")
	}
	// Why default off: dev boxes with LM Studio caches merge into /api/tags and list tests.
	if os.Getenv("OLLAMA_LMSTUDIO_IMPORT") == "" {
		_ = os.Setenv("OLLAMA_LMSTUDIO_IMPORT", "false")
	}
	// Why default off: LA18 cooldown would turn a second GetRunner after a mocked load
	// failure into 503 instead of the original error the test asserts.
	if os.Getenv("ZEROLLAMA_LOAD_COOLDOWN") == "" {
		_ = os.Setenv("ZEROLLAMA_LOAD_COOLDOWN", "0")
	}
	// Why unset runtime env: operator shells often export ZEROLLAMA_RUNTIME_URL for smokes;
	// sched tests use synthetic GGUFs and expect ggml load unless they opt into runtime.
	for _, k := range []string{
		"ZEROLLAMA_RUNTIME_URL",
		"ZEROLLAMA_RUNTIME",
		"OLLAMA_RUNTIME_ALL",
		"ZEROLLAMA_RUNTIME_EMBED",
	} {
		_ = os.Unsetenv(k)
	}
	// Why unset OLLAMA_MODELS: production shells may export OLLAMA_MODELS pointing to a
	// real model store. Tests that call CreateHandler/ChatHandler write synthetic GGUF
	// blobs into the model store; if it points to production the blobs land there but
	// may not match what the scheduler finds at load time on the same path. Clearing it
	// forces createRequest to use t.TempDir() as an isolated, per-test blob store.
	// createBinFile/createRequest also refuse non-temp paths as a second line of defense.
	if inherited := os.Getenv("OLLAMA_MODELS"); inherited != "" && !isTestModelsPath(inherited) {
		slog.Warn("unsetting host OLLAMA_MODELS for tests (would write into a live model store)",
			"path", inherited)
	}
	_ = os.Unsetenv("OLLAMA_MODELS")
	// GetModel refreshes a parsed tag from storage. An operator shell that
	// exports the storage secret would make that refresh rewrite test manifests.
	for _, k := range []string{
		"ZEROLLAMA_STORAGE_SECRET",
		"ZEROLLAMA_STORAGE_SECRET_FILE",
		"ZEROLLAMA_STORAGE_SERVERS",
	} {
		_ = os.Unsetenv(k)
	}
	remotestore.ResetDefault()
	os.Setenv("OLLAMA_DEBUG", "1")
	logger := slog.New(slog.NewTextHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelDebug}))
	slog.SetDefault(logger)
	os.Exit(m.Run())
}

func TestSchedInit(t *testing.T) {
	ctx, done := context.WithCancel(t.Context())
	defer done()
	s := InitScheduler(ctx)
	s.loadedMu.Lock()
	require.NotNil(t, s.loaded)
	s.loadedMu.Unlock()
}

func TestSchedLoad(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond

	modelPath, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	req := &LlmRequest{
		ctx:             ctx,
		model:           &Model{ModelPath: modelPath},
		opts:            api.DefaultOptions(),
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		sessionDuration: &api.Duration{Duration: 2 * time.Second},
	}
	// Fail to load model first
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return nil, errors.New("something failed to load model blah")
	}
	gpus := []ml.DeviceInfo{}
	systemInfo := ml.SystemInfo{}
	s.load(req, systemInfo, gpus, false)
	require.Empty(t, req.successCh)
	require.Len(t, req.errCh, 1)
	s.loadedMu.Lock()
	require.Empty(t, s.loaded)
	s.loadedMu.Unlock()
	err := <-req.errCh
	require.Contains(t, err.Error(), "this model may be incompatible")

	server := &mockLlm{vramSize: 10, vramByGPU: map[ml.DeviceID]uint64{}}
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		server.modelPath = model
		return server, nil
	}
	s.load(req, systemInfo, gpus, false)
	select {
	case err := <-req.errCh:
		require.NoError(t, err)
	case resp := <-req.successCh:
		require.Equal(t, uint64(10), resp.vramSize)
		require.Equal(t, uint(1), resp.refCount)
		s.loadedMu.Lock()
		require.Len(t, s.loaded, 1)
		s.loadedMu.Unlock()
	}

	modelPath2, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	req.model.ModelPath = modelPath2
	server.waitResp = errors.New("wait failure")
	s.load(req, systemInfo, gpus, false)
	select {
	case err := <-req.errCh:
		require.Contains(t, err.Error(), "wait failure")
	case resp := <-req.successCh:
		t.Fatalf("unexpected success %v", resp)
	}
	s.loadedMu.Lock()
	runner := s.loaded[modelPath2]
	s.loadedMu.Unlock()
	require.NotNil(t, runner)
	require.Equal(t, uint(0), runner.refCount)
	time.Sleep(1 * time.Millisecond)
	require.Len(t, s.expiredCh, 1)
}

// Eviction can detachServer() (nil model) while WaitUntilRunning is in flight.
// Ready-path must not panic on runner.model.ShortName and must fail the request.
func TestSchedLoadEvictedDuringWait(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond

	modelPath, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	gate := make(chan struct{})
	server := &mockLlm{vramSize: 10, vramByGPU: map[ml.DeviceID]uint64{}, waitGate: gate}
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		server.modelPath = model
		return server, nil
	}

	req := &LlmRequest{
		ctx:             ctx,
		model:           &Model{ModelPath: modelPath, ShortName: "race-model"},
		opts:            api.DefaultOptions(),
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		sessionDuration: &api.Duration{Duration: 2 * time.Second},
	}
	s.load(req, ml.SystemInfo{}, nil, false)

	// Wait until runner is registered and blocked in WaitUntilRunning.
	var runner *runnerRef
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		defer s.loadedMu.Unlock()
		runner = s.loaded[schedulerModelKey(req.model)]
		return runner != nil && runner.loading
	}, time.Second, 5*time.Millisecond)

	runner.refMu.Lock()
	leaked := runner.detachServer()
	runner.refMu.Unlock()
	closeLlamaServer(leaked)

	close(gate)

	select {
	case err := <-req.errCh:
		require.ErrorContains(t, err, "unloaded during load")
	case resp := <-req.successCh:
		t.Fatalf("unexpected success after eviction: %v", resp)
	case <-ctx.Done():
		t.Fatal("timed out waiting for load failure")
	}
}

type reqBundle struct {
	ctx     context.Context //nolint:containedctx
	ctxDone func()
	srv     *mockLlm
	req     *LlmRequest
}

func (scenario *reqBundle) newServer(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
	scenario.srv.modelPath = model
	return scenario.srv, nil
}

func newScenarioRequest(t *testing.T, ctx context.Context, modelName string, vramSize uint64, duration *api.Duration, vramByGPU map[ml.DeviceID]uint64) *reqBundle {
	b := &reqBundle{}
	b.ctx, b.ctxDone = context.WithCancel(ctx)
	t.Helper()

	p, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	model := &Model{Name: modelName, ModelPath: p}
	if duration == nil {
		duration = &api.Duration{Duration: 5 * time.Millisecond}
	}
	b.req = &LlmRequest{
		ctx:             b.ctx,
		model:           model,
		opts:            api.DefaultOptions(),
		sessionDuration: duration,
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
	}
	b.srv = &mockLlm{vramSize: vramSize, vramByGPU: vramByGPU}
	return b
}

func getGpuFn(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
	slog.Info("test getGpuFn called", "runners", runners)
	g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
	g.TotalMemory = 24 * format.GigaByte
	g.FreeMemory = 12 * format.GigaByte
	return []ml.DeviceInfo{g}
}

func getSystemInfoFn() ml.SystemInfo {
	slog.Info("test getSystemInfoFn called")
	return ml.SystemInfo{
		TotalMemory: 32 * format.GigaByte,
		FreeMemory:  26 * format.GigaByte,
	}
}

func TestSchedRequestsSameModelSameRequest(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	a := newScenarioRequest(t, ctx, "ollama-model-1", 10, &api.Duration{Duration: 5 * time.Millisecond}, nil)
	b := newScenarioRequest(t, ctx, "ollama-model-1", 11, &api.Duration{Duration: 0}, nil)
	b.req.model = a.req.model

	s.newServerFn = a.newServer
	slog.Info("a")
	require.True(t, s.pending.Push(a.req))
	require.Equal(t, 1, s.pending.Len())
	s.Run(ctx)
	select {
	case resp := <-a.req.successCh:
		require.Equal(t, resp.llama, a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, a.req.errCh)
	case err := <-a.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}

	// Same runner as first request due to not needing a reload
	s.newServerFn = b.newServer
	slog.Info("b")
	require.True(t, s.pending.Push(b.req))
	select {
	case resp := <-b.req.successCh:
		require.Equal(t, resp.llama, a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, b.req.errCh)
	case err := <-b.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
}

func TestSchedRequestsSimpleReloadSameModel(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 5000*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	a := newScenarioRequest(t, ctx, "ollama-model-1", 10, &api.Duration{Duration: 5 * time.Millisecond}, nil)
	b := newScenarioRequest(t, ctx, "ollama-model-1", 20, &api.Duration{Duration: 5 * time.Millisecond}, nil)
	tmpModel := *a.req.model
	b.req.model = &tmpModel

	s.newServerFn = a.newServer
	slog.Info("a")
	require.True(t, s.pending.Push(a.req))
	require.Equal(t, 1, s.pending.Len())
	s.Run(ctx)
	select {
	case resp := <-a.req.successCh:
		require.Equal(t, resp.llama, a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, a.req.errCh)
	case err := <-a.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}

	// Trigger a reload
	s.newServerFn = b.newServer
	b.req.model.AdapterPaths = []string{"new"}
	slog.Info("b")
	require.True(t, s.pending.Push(b.req))
	// finish first two requests, so model can reload
	time.Sleep(1 * time.Millisecond)
	a.ctxDone()
	// Report recovered VRAM usage
	time.Sleep(1 * time.Millisecond)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		slog.Info("altered getGpuFn called")
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 24 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	select {
	case resp := <-b.req.successCh:
		require.Equal(t, resp.llama, b.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, b.req.errCh)
	case err := <-b.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
}

func TestSchedRequestsMultipleLoadedModels(t *testing.T) {
	slog.Info("TestRequestsMultipleLoadedModels")
	ctx, done := context.WithTimeout(t.Context(), 1000*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn // 1 Metal GPU
	s.getSystemInfoFn = getSystemInfoFn

	// Multiple loaded models
	a := newScenarioRequest(t, ctx, "model-a-1g-gpu", 1*format.GigaByte, nil, map[ml.DeviceID]uint64{{Library: "Metal"}: 1 * format.GigaByte})
	a.req.sessionDuration = &api.Duration{Duration: 5 * time.Millisecond}
	b := newScenarioRequest(t, ctx, "model-b-10g-gpu", 10*format.GigaByte, nil, map[ml.DeviceID]uint64{{Library: "Metal"}: 10 * format.GigaByte})
	b.req.sessionDuration = &api.Duration{Duration: 5 * time.Millisecond}
	c := newScenarioRequest(t, ctx, "model-c-10g-cpu", 10*format.GigaByte, nil, nil /* No GPU load */)
	c.req.opts.NumGPU = 0                                                                                                                         // CPU load, will be allowed
	b.req.sessionDuration = &api.Duration{Duration: 10 * time.Millisecond}                                                                        // longer than b to cause the scheduler to favor unloading b over c
	d := newScenarioRequest(t, ctx, "model-d-10g-gpu", 13*format.GigaByte, nil, map[ml.DeviceID]uint64{{Library: "Metal"}: 13 * format.GigaByte}) // Needs prior unloaded

	s.newServerFn = a.newServer
	slog.Info("Loading A")
	require.True(t, s.pending.Push(a.req))
	s.Run(ctx)
	select {
	case resp := <-a.req.successCh:
		require.Equal(t, resp.llama, a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, a.req.errCh)
	case err := <-a.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 1)
	s.loadedMu.Unlock()

	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "0")
	s.newServerFn = b.newServer
	slog.Info("Loading B")
	require.True(t, s.pending.Push(b.req))
	select {
	case resp := <-b.req.successCh:
		require.Equal(t, resp.llama, b.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, b.req.errCh)
	case err := <-b.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 2)
	s.loadedMu.Unlock()

	// This is a CPU load with NumGPU = 0 so it should load
	s.newServerFn = c.newServer
	slog.Info("Loading C")
	require.True(t, s.pending.Push(c.req))
	select {
	case resp := <-c.req.successCh:
		require.Equal(t, resp.llama, c.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, c.req.errCh)
	case err := <-c.req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		slog.Info("FAIL: scheduler state", "s.loaded", s.loaded)
		t.Fatal("timeout")
	}
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 3)
	s.loadedMu.Unlock()

	// Try to load a model that won't fit
	s.newServerFn = d.newServer
	slog.Info("d")
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 3)
	s.loadedMu.Unlock()
	a.ctxDone() // Won't help since this one isn't big enough to make room
	time.Sleep(2 * time.Millisecond)
	require.True(t, s.pending.Push(d.req))
	// finish prior request, so new model can load
	time.Sleep(6 * time.Millisecond)
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 2)
	s.loadedMu.Unlock()
	// Mark b done so it can unload
	b.ctxDone()
	// Report recovered VRAM usage so scheduler will finish waiting and unload
	time.Sleep(1 * time.Millisecond)
	s.getGpuFn = func(ctx context.Context, runners []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		g := ml.DeviceInfo{DeviceID: ml.DeviceID{Library: "Metal"}}
		g.TotalMemory = 24 * format.GigaByte
		g.FreeMemory = 24 * format.GigaByte
		return []ml.DeviceInfo{g}
	}
	select {
	case resp := <-d.req.successCh:
		require.Equal(t, resp.llama, d.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, d.req.errCh)
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	// Wait for b to close
closeWait:
	for {
		select {
		case <-ctx.Done():
			t.Fatal("timeout")
		default:
			if b.srv.closeCalled {
				break closeWait
			}
			time.Sleep(1 * time.Millisecond)
		}
	}
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 2)
	s.loadedMu.Unlock()
}

func TestSchedGetRunner(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 3*time.Second)
	defer done()

	a := newScenarioRequest(t, ctx, "ollama-model-1a", 10, &api.Duration{Duration: 2 * time.Millisecond}, nil)
	b := newScenarioRequest(t, ctx, "ollama-model-1b", 10, &api.Duration{Duration: 2 * time.Millisecond}, nil)
	c := newScenarioRequest(t, ctx, "ollama-model-1c", 10, &api.Duration{Duration: 2 * time.Millisecond}, nil)
	t.Setenv("OLLAMA_MAX_QUEUE", "1")
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	s.newServerFn = a.newServer
	slog.Info("a")
	successCh1a, errCh1a, _ := s.GetRunner(a.ctx, a.req.model, a.req.opts, a.req.sessionDuration, nil)
	require.Equal(t, 1, s.pending.Len())
	slog.Info("b")
	successCh1b, errCh1b, _ := s.GetRunner(b.ctx, b.req.model, b.req.opts, b.req.sessionDuration, nil)
	require.Equal(t, 1, s.pending.Len())
	require.Empty(t, successCh1b)
	require.Len(t, errCh1b, 1)
	err := <-errCh1b
	require.Contains(t, err.Error(), "server busy")
	s.Run(ctx)
	select {
	case resp := <-successCh1a:
		require.Equal(t, resp.llama, a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, errCh1a)
	case err := <-errCh1a:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	a.ctxDone() // Set "a" model to idle so it can unload
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 1)
	s.loadedMu.Unlock()

	c.req.model.ModelPath = "bad path"
	slog.Info("c")
	successCh1c, errCh1c, _ := s.GetRunner(c.ctx, c.req.model, c.req.opts, c.req.sessionDuration, nil)
	// Starts in pending channel, then should be quickly processed to return an error
	time.Sleep(50 * time.Millisecond) // Long enough for the "a" model to expire and unload
	require.Empty(t, successCh1c)
	s.loadedMu.Lock()
	require.Empty(t, s.loaded)
	s.loadedMu.Unlock()
	require.Len(t, errCh1c, 1)
	err = <-errCh1c
	require.Contains(t, err.Error(), "bad path")
	b.ctxDone()
}

func TestGetRunnerWaitsUntilUnloadParks(t *testing.T) {
	ctx := context.Background()
	s := InitScheduler(ctx)
	model := &Model{Name: "gemma4:26b-optiq"}
	key := schedulerModelKey(model)
	s.loadedMu.Lock()
	ch, owned := s.trackModelCloseLocked(key)
	s.loadedMu.Unlock()
	if !owned || ch == nil {
		t.Fatal("expected to own the unload")
	}

	reqCtx, reqCancel := context.WithCancel(ctx)
	defer reqCancel()
	opts := api.DefaultOptions()
	opts.NumCtx = 81920
	queued := make(chan struct{})
	go func() {
		s.GetRunner(reqCtx, model, opts, &api.Duration{Duration: 30 * time.Minute}, nil)
		close(queued)
	}()

	deadline := time.Now().Add(2 * time.Second)
	for s.modelCloseWaiters.Load() == 0 {
		if time.Now().After(deadline) {
			t.Fatal("GetRunner did not wait for the park")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if s.pending.Len() != 0 {
		t.Fatal("queued a load while the session is still parking")
	}

	s.finishModelClose(key, ch)
	select {
	case <-queued:
	case <-time.After(2 * time.Second):
		t.Fatal("GetRunner stayed blocked after the park finished")
	}
	if s.pending.Len() != 1 {
		t.Fatalf("pending %d, want the load that restores the parked session", s.pending.Len())
	}
}

func TestPendingLoadWaitsUntilUnloadParks(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := InitScheduler(ctx)
	model := &Model{Name: "gemma4:26b-optiq"}
	key := schedulerModelKey(model)
	loaded := make(chan struct{}, 1)
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo { return nil }
	s.getSystemInfoFn = func() ml.SystemInfo { return ml.SystemInfo{} }
	s.loadFn = func(*LlmRequest, ml.SystemInfo, []ml.DeviceInfo, bool) bool {
		select {
		case loaded <- struct{}{}:
		default:
		}
		return false
	}
	s.loadedMu.Lock()
	ch, owned := s.trackModelCloseLocked(key)
	s.loadedMu.Unlock()
	if !owned || ch == nil {
		t.Fatal("expected to own the unload")
	}

	opts := api.DefaultOptions()
	req := &LlmRequest{
		ctx:             ctx,
		model:           model,
		opts:            opts,
		sessionDuration: &api.Duration{Duration: 30 * time.Minute},
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
	}
	if !s.pending.Push(req) {
		t.Fatal("queue the retry")
	}

	s.processOnePending(ctx)
	select {
	case <-loaded:
		t.Fatal("started a load while the session is still parking")
	default:
	}
	if s.pending.Len() != 1 {
		t.Fatalf("pending %d, want the request held until the park finishes", s.pending.Len())
	}

	s.finishModelClose(key, ch)
	s.processOnePending(ctx)
	select {
	case <-loaded:
	default:
		t.Fatal("load did not start after the park finished")
	}
}

func TestSchedGetRunnerUsesDigestKeyWhenModelPathEmpty(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	opts := api.DefaultOptions()
	opts.NumCtx = 4

	loadedModel := &Model{Name: "safetensors-a", Digest: "sha-a"}
	loadedRunner := &runnerRef{
		model:       loadedModel,
		modelKey:    schedulerModelKey(loadedModel),
		llama:       &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}},
		Options:     &opts,
		numParallel: 1,
	}

	s.loadedMu.Lock()
	s.loaded[loadedRunner.modelKey] = loadedRunner
	s.loadedMu.Unlock()

	reqModel := &Model{Name: "safetensors-b", Digest: "sha-b"}
	successCh, errCh, _ := s.GetRunner(ctx, reqModel, opts, nil, nil)

	require.Empty(t, successCh)
	require.Empty(t, errCh)
	require.Equal(t, 1, s.pending.Len())
}

func TestLoadContextSurvivesClientCancelWhenKept(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	kept := &LlmRequest{
		ctx:             ctx,
		sessionDuration: &api.Duration{Duration: 30 * time.Minute},
	}
	if err := loadContext(kept).Err(); err != nil {
		t.Fatalf("keep_alive load died with the client: %v", err)
	}
	drop := &LlmRequest{
		ctx:             ctx,
		sessionDuration: &api.Duration{Duration: 0},
	}
	if loadContext(drop).Err() == nil {
		t.Fatal("keep_alive 0 kept loading after the client left")
	}
	if loadContext(&LlmRequest{ctx: ctx}).Err() == nil {
		t.Fatal("omitted keep_alive kept loading after the client left")
	}
}

func TestSchedGetRunnerReusesSameDigestWhenModelPathEmpty(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	opts := api.DefaultOptions()
	opts.NumCtx = 4

	loadedModel := &Model{Name: "safetensors-a", Digest: "sha-a"}
	loadedRunner := &runnerRef{
		model:       loadedModel,
		modelKey:    schedulerModelKey(loadedModel),
		llama:       &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}},
		Options:     &opts,
		numParallel: 1,
	}

	s.loadedMu.Lock()
	s.loaded[loadedRunner.modelKey] = loadedRunner
	s.loadedMu.Unlock()

	reqCtx, cancelReq := context.WithCancel(ctx)
	successCh, errCh, _ := s.GetRunner(reqCtx, &Model{Name: "safetensors-a-copy", Digest: "sha-a"}, opts, nil, nil)
	cancelReq()

	select {
	case runner := <-successCh:
		require.Equal(t, loadedRunner, runner)
	default:
		t.Fatal("expected existing runner to be reused")
	}

	require.Empty(t, errCh)
	require.Zero(t, s.pending.Len())
}

func TestSchedExpireRunner(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 20*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond

	modelPath, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	req := &LlmRequest{
		ctx:             ctx,
		model:           &Model{ModelPath: modelPath},
		opts:            api.DefaultOptions(),
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		sessionDuration: &api.Duration{Duration: 2 * time.Minute},
	}

	gpus := []ml.DeviceInfo{}
	systemInfo := ml.SystemInfo{}
	server := &mockLlm{vramSize: 10, vramByGPU: map[ml.DeviceID]uint64{}}
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		server.modelPath = model
		return server, nil
	}
	s.load(req, systemInfo, gpus, false)

	select {
	case err := <-req.errCh:
		if err != nil {
			t.Fatalf("expected no errors when loading, got '%s'", err.Error())
		}
	case resp := <-req.successCh:
		s.loadedMu.Lock()
		if resp.refCount != uint(1) || len(s.loaded) != 1 {
			t.Fatalf("expected a model to be loaded")
		}
		s.loadedMu.Unlock()
	}

	s.expireRunner(&Model{ModelPath: modelPath})

	s.finishedReqCh <- req
	s.processCompleted(ctx)

	s.loadedMu.Lock()
	if len(s.loaded) != 0 {
		t.Fatalf("expected model to be unloaded")
	}
	s.loadedMu.Unlock()
}

func TestSchedExpireRunnerByShortName(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond

	modelPath, _ := createBinFile(t, ggml.KV{
		"general.architecture":          "llama",
		"llama.context_length":          uint32(32),
		"llama.embedding_length":        uint32(4096),
		"llama.block_count":             uint32(1),
		"llama.attention.head_count":    uint32(32),
		"llama.attention.head_count_kv": uint32(32),
		"tokenizer.ggml.tokens":         []string{" "},
		"tokenizer.ggml.scores":         []float32{0},
		"tokenizer.ggml.token_type":     []int32{0},
	}, []*ggml.Tensor{
		{Name: "blk.0.attn.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
		{Name: "output.weight", Kind: uint32(0), Offset: uint64(0), Shape: []uint64{1, 1, 1, 1}, WriterTo: bytes.NewReader(make([]byte, 32))},
	})

	req := &LlmRequest{
		ctx:             ctx,
		model:           &Model{ModelPath: modelPath, ShortName: "expire-by-name"},
		opts:            api.DefaultOptions(),
		successCh:       make(chan *runnerRef, 1),
		errCh:           make(chan error, 1),
		sessionDuration: &api.Duration{Duration: 2 * time.Minute},
	}
	s.newServerFn = func(systemInfo ml.SystemInfo, gpus []ml.DeviceInfo, model string, f *ggml.GGML, adapters []string, projectors []string, opts api.Options, numParallel int, config llm.LlamaServerConfig) (llm.LlamaServer, error) {
		return &mockLlm{vramSize: 10, vramByGPU: map[ml.DeviceID]uint64{}}, nil
	}
	s.load(req, ml.SystemInfo{}, nil, false)

	select {
	case err := <-req.errCh:
		if err != nil {
			t.Fatalf("load failed: %v", err)
		}
	case <-req.successCh:
	}

	s.expireRunner(&Model{ShortName: "expire-by-name"})
	s.finishedReqCh <- req
	s.processCompleted(ctx)

	s.loadedMu.Lock()
	if len(s.loaded) != 0 {
		t.Fatalf("expected model to be unloaded")
	}
	s.loadedMu.Unlock()
}

// TODO - add one scenario that triggers the bogus finished event with positive ref count
func TestSchedPrematureExpired(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 1000*time.Millisecond)
	defer done()

	// Same model, same request
	scenario1a := newScenarioRequest(t, ctx, "ollama-model-1a", 10, &api.Duration{Duration: 100 * time.Millisecond}, nil)
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn
	s.newServerFn = scenario1a.newServer
	successCh1a, errCh1a, _ := s.GetRunner(scenario1a.ctx, scenario1a.req.model, scenario1a.req.opts, scenario1a.req.sessionDuration, nil)
	require.Equal(t, 1, s.pending.Len())
	s.Run(ctx)
	select {
	case resp := <-successCh1a:
		require.Equal(t, resp.llama, scenario1a.srv)
		require.Zero(t, s.pending.Len())
		require.Empty(t, errCh1a)
		s.loadedMu.Lock()
		require.Len(t, s.loaded, 1)
		s.loadedMu.Unlock()
		slog.Info("sending premature expired event now")
		s.expiredCh <- resp // Shouldn't happen in real life, but make sure its safe
	case err := <-errCh1a:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	time.Sleep(scenario1a.req.sessionDuration.Duration)
	scenario1a.ctxDone()
	require.Eventually(t, func() bool {
		key := schedulerModelKey(scenario1a.req.model)
		s.loadedMu.Lock()
		runner := s.loaded[key]
		s.loadedMu.Unlock()
		if runner == nil {
			return true
		}
		runner.refMu.Lock()
		rc := runner.refCount
		runner.refMu.Unlock()
		return rc == 0
	}, 200*time.Millisecond, 5*time.Millisecond, "refCount should drop after ctx cancel")
	time.Sleep(20 * time.Millisecond)
	require.Empty(t, s.finishedReqCh)
	require.Eventually(t, func() bool {
		s.loadedMu.Lock()
		defer s.loadedMu.Unlock()
		return len(s.loaded) == 0
	}, 300*time.Millisecond, 5*time.Millisecond, "runner should unload after keep_alive")

	// also shouldn't happen in real life
	s.finishedReqCh <- scenario1a.req
	time.Sleep(5 * time.Millisecond)
}

func TestUseLoadedRunnerKeepsLeaseWhenKeepAliveOmitted(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()
	req := &LlmRequest{
		ctx:       ctx,
		opts:      api.DefaultOptions(),
		successCh: make(chan *runnerRef, 1),
	}
	finished := make(chan *LlmRequest, 1)
	runner := &runnerRef{llama: &mockLlm{}, sessionDuration: time.Hour, numParallel: 1}
	req.useLoadedRunner(runner, finished)
	if runner.sessionDuration != time.Hour {
		t.Fatalf("omitted keep_alive reset the lease to %s", runner.sessionDuration)
	}
}

func TestEffectiveMaxRunnersSkipsDiscoveryBelowTheFloor(t *testing.T) {
	s := InitScheduler(t.Context())
	var calls int
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		calls++
		return []ml.DeviceInfo{{}, {}}
	}
	if got := s.effectiveMaxRunners(t.Context(), nil, nil, 0, 0); got != uint(defaultModelsPerGPU) || calls != 0 {
		t.Fatalf("below the floor: got %d calls %d", got, calls)
	}
	want := uint(defaultModelsPerGPU * 2)
	if got := s.effectiveMaxRunners(t.Context(), nil, nil, 0, defaultModelsPerGPU); got != want || calls != 1 {
		t.Fatalf("at the floor: got %d calls %d", got, calls)
	}
	if got := s.effectiveMaxRunners(t.Context(), nil, nil, 0, defaultModelsPerGPU); got != want || calls != 1 {
		t.Fatalf("cached: got %d calls %d", got, calls)
	}
	if got := s.effectiveMaxRunners(t.Context(), nil, nil, 4, defaultModelsPerGPU); got != 4 {
		t.Fatalf("configured cap: got %d", got)
	}
}

func TestSchedUseLoadedRunner(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	req := &LlmRequest{
		ctx:             ctx,
		opts:            api.DefaultOptions(),
		successCh:       make(chan *runnerRef, 1),
		sessionDuration: &api.Duration{Duration: 2},
	}
	finished := make(chan *LlmRequest)
	llm1 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	r1 := &runnerRef{llama: llm1, sessionDuration: 1, numParallel: 1}
	req.useLoadedRunner(r1, finished)
	require.Equal(t, uint(1), r1.refCount)
	require.Equal(t, time.Duration(2), r1.sessionDuration)
	select {
	case success := <-req.successCh:
		require.Equal(t, r1, success)
	case err := <-req.errCh:
		t.Fatal(err.Error())
	case <-ctx.Done():
		t.Fatal("timeout")
	}
	done()
	fin := <-finished
	require.Equal(t, req, fin)
}

func TestSchedUpdateFreeSpace(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()
	gpus := []ml.DeviceInfo{
		{
			DeviceID: ml.DeviceID{
				ID: "1",
			},
		},
		{
			DeviceID: ml.DeviceID{
				ID: "2",
			},
		},
	}
	gpus[0].TotalMemory = 1000
	gpus[0].FreeMemory = 900
	gpus[1].TotalMemory = 2000
	gpus[1].FreeMemory = 1900
	gpuIDs := []ml.DeviceID{
		{
			ID: "1",
		},
		{
			ID: "2",
		},
	}
	llm1 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{{ID: "1"}: 50, {ID: "2"}: 50}}
	llm2 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{{ID: "1"}: 125, {ID: "2"}: 75}}
	r1 := &runnerRef{llama: llm1, gpus: gpuIDs, numParallel: 1}
	r2 := &runnerRef{llama: llm2, gpus: gpuIDs, numParallel: 1}

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.loadedMu.Lock()
	s.loaded["a"] = r1
	s.loaded["b"] = r2
	s.loadedMu.Unlock()

	s.updateFreeSpace(gpus)
	require.Equal(t, uint64(1000-50-125), gpus[0].FreeMemory)
	require.Equal(t, uint64(2000-50-75), gpus[1].FreeMemory)
}

func TestSchedFindRunnerToUnload(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	r1 := &runnerRef{refCount: 1, sessionDuration: 1, numParallel: 1}
	r2 := &runnerRef{sessionDuration: 2, numParallel: 1}

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.loadedMu.Lock()
	s.loaded["a"] = r1
	s.loaded["b"] = r2
	s.loadedMu.Unlock()

	resp := s.findRunnerToUnload()
	require.Equal(t, r2, resp)
	r2.refCount = 1
	resp = s.findRunnerToUnload()
	require.Equal(t, r1, resp)
}

func TestSchedNeedsReload(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	llm := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	do := api.DefaultOptions()
	runner := &runnerRef{
		model: &Model{
			AdapterPaths:   []string{"adapter1"},
			ProjectorPaths: []string{"projector1"},
		},
		Options:     &do,
		llama:       llm,
		numParallel: 1,
	}
	req := &LlmRequest{
		model: &Model{
			AdapterPaths:   []string{"adapter2"},
			ProjectorPaths: []string{"projector2"},
		},
		opts: api.DefaultOptions(),
	}
	resp := runner.needsReload(ctx, req)
	require.True(t, resp)
	req.model.AdapterPaths = runner.model.AdapterPaths
	resp = runner.needsReload(ctx, req)
	require.True(t, resp)
	req.model.ProjectorPaths = runner.model.ProjectorPaths
	runner.loading = true
	req.opts.NumBatch = 1234
	resp = runner.needsReload(ctx, req)
	require.False(t, resp) // coalesce while loading; opts apply on next load after current finishes
	req.opts.NumBatch = runner.Options.NumBatch
	runner.loading = false
	llm.pingResp = errors.New("foo")
	resp = runner.needsReload(ctx, req)
	require.True(t, resp)
	llm.pingResp = nil
	resp = runner.needsReload(ctx, req)
	require.False(t, resp)
	req.opts.NumGPU = 99
	resp = runner.needsReload(ctx, req)
	require.True(t, resp)
	req.opts.NumGPU = -1
	resp = runner.needsReload(ctx, req)
	require.False(t, resp)
}

func TestSchedNeedsReloadEffectiveNumCtx(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	llm := &mockLlm{
		vramByGPU:     map[ml.DeviceID]uint64{},
		contextLength: 4096,
	}
	do := api.DefaultOptions()
	do.NumCtx = 131072 // stored Options still show pre-clamp request
	runner := &runnerRef{
		model:   &Model{},
		Options: &do,
		llama:   llm,
	}
	req := &LlmRequest{
		model: &Model{},
		opts:  api.DefaultOptions(),
	}
	req.opts.NumCtx = 131072
	require.True(t, runner.needsReload(ctx, req), "must reload when request ctx > effective ctx")

	runner.Options.NumCtx = 4096
	req.opts.NumCtx = 4096
	require.False(t, runner.needsReload(ctx, req), "must not reload when request matches effective ctx")

	req.opts.NumCtx = 8192
	require.True(t, runner.needsReload(ctx, req), "must reload when request ctx grows beyond effective")

	// Requesting less context than loaded is fine — reuse the runner.
	req.opts.NumCtx = 2048
	require.False(t, runner.needsReload(ctx, req), "must not reload when request ctx < effective ctx")
}

type growMockLlm struct {
	mockLlm
}

func (g *growMockLlm) GrowNumCtx(ctx context.Context, n int) error {
	g.contextLength = n
	return nil
}

type shrinkMockLlm struct {
	mockLlm
	shrinkTo int
	calls    int
}

func (g *shrinkMockLlm) ShrinkNumCtx(ctx context.Context, n int) error {
	g.calls++
	g.shrinkTo = n
	g.contextLength = n
	return nil
}

func TestTryShrinkIdleKVSkipsBusyAndExcept(t *testing.T) {
	s := InitScheduler(t.Context())
	idle := &shrinkMockLlm{mockLlm: mockLlm{contextLength: 32768}}
	busy := &shrinkMockLlm{mockLlm: mockLlm{contextLength: 32768}}
	keep := &shrinkMockLlm{mockLlm: mockLlm{contextLength: 32768}}
	ggml := &mockLlm{contextLength: 32768}

	s.loaded["idle"] = &runnerRef{
		modelKey:  "idle",
		modelPath: "idle.gguf",
		refCount:  0,
		llama:     idle,
		Options:   &api.Options{Runner: api.Runner{NumCtx: 32768}},
	}
	s.loaded["busy"] = &runnerRef{
		modelKey:  "busy",
		modelPath: "busy.gguf",
		refCount:  1,
		llama:     busy,
		Options:   &api.Options{Runner: api.Runner{NumCtx: 32768}},
	}
	s.loaded["keep"] = &runnerRef{
		modelKey:  "keep",
		modelPath: "keep.gguf",
		refCount:  0,
		llama:     keep,
		Options:   &api.Options{Runner: api.Runner{NumCtx: 32768}},
	}
	s.loaded["ggml"] = &runnerRef{
		modelKey:  "ggml",
		modelPath: "ggml.gguf",
		refCount:  0,
		llama:     ggml,
		Options:   &api.Options{Runner: api.Runner{NumCtx: 32768}},
	}

	n := s.tryShrinkIdleKV(t.Context(), "keep")
	require.Equal(t, 1, n)
	require.Equal(t, 1, idle.calls)
	require.Equal(t, kvReclaimFloor, idle.contextLength)
	require.Equal(t, kvReclaimFloor, s.loaded["idle"].Options.NumCtx)
	require.Zero(t, busy.calls)
	require.Zero(t, keep.calls)
	require.Equal(t, 32768, ggml.contextLength)
}

func TestSchedGrowNumCtxAvoidsReload(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	llm := &growMockLlm{mockLlm: mockLlm{
		vramByGPU:     map[ml.DeviceID]uint64{},
		contextLength: 4096,
	}}
	do := api.DefaultOptions()
	do.NumCtx = 4096
	runner := &runnerRef{
		model:   &Model{},
		Options: &do,
		llama:   llm,
	}
	req := &LlmRequest{
		model: &Model{},
		opts:  api.DefaultOptions(),
	}
	req.opts.NumCtx = 8192
	require.False(t, runner.needsReload(ctx, req), "GrowNumCtx should avoid reload")
	require.Equal(t, 8192, llm.contextLength)
	require.Equal(t, 8192, runner.Options.NumCtx)
}

func TestSyncRunnerLoadOptions(t *testing.T) {
	do := api.DefaultOptions()
	do.NumCtx = 131072
	do.NumBatch = 256 // explicit user request, smaller than default 512
	runner := &runnerRef{
		model:   &Model{ShortName: "m"},
		Options: &do,
		llama:   &mockLlm{contextLength: 4096},
	}
	syncRunnerLoadOptions(runner)
	require.Equal(t, 4096, runner.Options.NumCtx, "NumCtx must be synced to effective ctx")
	require.Equal(t, 256, runner.Options.NumBatch, "explicit NumBatch below effective ctx must be preserved")

	// NumBatch exceeding effective ctx should be clamped down.
	runner.Options.NumBatch = 65536
	syncRunnerLoadOptions(runner)
	require.Equal(t, 4096, runner.Options.NumBatch, "NumBatch > effective ctx must be clamped to effective ctx")
}

func TestSchedUnloadAllRunners(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	llm1 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	llm2 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.unloadAllRunners()

	r1 := &runnerRef{llama: llm1, numParallel: 1}
	r2 := &runnerRef{llama: llm2, numParallel: 1}

	s.loadedMu.Lock()
	s.loaded["a"] = r1
	s.loaded["b"] = r2
	s.loadedMu.Unlock()
	s.unloadAllRunners()

	require.True(t, llm1.closeCalled)
	require.True(t, llm2.closeCalled)
}

// TestProcessExpiredRunnerDoesNotHoldLocksDuringClose reproduces the production hang:
// llama.Close blocked while loadedMu was held, so /api/ps and fleet status wedged forever.
func TestProcessExpiredRunnerDoesNotHoldLocksDuringClose(t *testing.T) {
	ctx := t.Context()
	s := InitScheduler(ctx)
	s.waitForRecovery = 5 * time.Millisecond
	s.getGpuFn = func(context.Context, []ml.FilteredRunnerDiscovery) []ml.DeviceInfo {
		return []ml.DeviceInfo{{DeviceID: ml.DeviceID{Library: "CUDA", ID: "0"}, TotalMemory: 16 << 30, FreeMemory: 8 << 30}}
	}

	block := make(chan struct{})
	srv := &mockLlm{closeBlock: block, vramByGPU: map[ml.DeviceID]uint64{}}
	runner := &runnerRef{
		model:        &Model{ShortName: "gemma:abort"},
		modelKey:     "gemma-key",
		modelPath:    "/tmp/gemma",
		llama:        srv,
		pid:          4242,
		gpus:         []ml.DeviceID{{Library: "CUDA", ID: "0"}},
		discreteGPUs: true,
		vramSize:     1 << 30,
	}
	s.loadedMu.Lock()
	s.loaded[runner.modelKey] = runner
	s.loadedMu.Unlock()

	unloadDone := make(chan struct{})
	go func() {
		s.processExpiredRunner(runner)
		close(unloadDone)
	}()

	// Close is blocked; snapshots must still complete (proves loadedMu is free).
	deadline := time.Now().Add(2 * time.Second)
	sawSnapshot := false
	for time.Now().Before(deadline) {
		_ = s.ProcessModelsSnapshot()
		_ = s.InferenceFleetSnapshot()
		sawSnapshot = true
		select {
		case <-unloadDone:
			t.Fatal("unload finished before Close was unblocked")
		default:
		}
		break
	}
	require.True(t, sawSnapshot)

	close(block)
	select {
	case <-unloadDone:
	case <-time.After(2 * time.Second):
		t.Fatal("processExpiredRunner did not finish after Close unblocked")
	}
	require.True(t, srv.closeCalled)
	require.Empty(t, s.loaded)
}

func TestInferenceFleetSnapshotLockOrderWithUnload(t *testing.T) {
	ctx := t.Context()
	s := InitScheduler(ctx)

	runner := &runnerRef{
		model:    &Model{ShortName: "llama3:latest"},
		modelKey: "test-key",
		llama:    &mockLlm{},
		loadedMeta: api.LoadedModelMetadata{
			NumCtx:   4096,
			ProbedAt: time.Now().UTC(),
		},
	}
	s.loadedMu.Lock()
	s.loaded["test-key"] = runner
	s.loadedMu.Unlock()

	// Old unload order was refMu → loadedMu. Fleet snapshot used to nest the opposite
	// (loadedMu → refMu), deadlocking the scheduler after llama-server crashes.
	var wg sync.WaitGroup
	wg.Add(2)
	go func() {
		defer wg.Done()
		runner.refMu.Lock()
		time.Sleep(50 * time.Millisecond)
		s.loadedMu.Lock()
		s.loadedMu.Unlock()
		runner.refMu.Unlock()
	}()
	go func() {
		defer wg.Done()
		time.Sleep(10 * time.Millisecond)
		_ = s.InferenceFleetSnapshot()
	}()

	done := make(chan struct{})
	go func() {
		wg.Wait()
		close(done)
	}()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		t.Fatal("deadlock between unload lock order and InferenceFleetSnapshot")
	}
}

func TestSchedUnloadAllRunnersDefersInUse(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer done()

	busy := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	idle := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond

	busyRunner := &runnerRef{llama: busy, modelPath: "image", numParallel: 1, refCount: 1}
	idleRunner := &runnerRef{llama: idle, modelPath: "llama", numParallel: 1}

	s.loadedMu.Lock()
	s.loaded["image"] = busyRunner
	s.loaded["llama"] = idleRunner
	s.loadedMu.Unlock()

	s.unloadAllRunners()

	require.False(t, busy.closeCalled, "in-use runner should not be closed immediately")
	require.True(t, idle.closeCalled, "idle runner should be closed")
}

func TestSchedUnload(t *testing.T) {
	llm1 := &mockLlm{vramByGPU: map[ml.DeviceID]uint64{}}
	r1 := &runnerRef{llama: llm1, numParallel: 1}
	r2 := &runnerRef{model: &Model{AdapterPaths: []string{"A"}}, numParallel: 1}
	r1.unload()
	require.True(t, llm1.closeCalled)
	r2.unload()
	require.Nil(t, r2.model)
}

func TestSchedAlreadyCanceled(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()
	dctx, done2 := context.WithCancel(ctx)
	done2()
	scenario1a := newScenarioRequest(t, dctx, "ollama-model-1", 10, &api.Duration{Duration: 0}, nil)
	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	slog.Info("scenario1a")
	require.True(t, s.pending.Push(scenario1a.req))
	require.Equal(t, 1, s.pending.Len())
	s.Run(ctx)
	time.Sleep(5 * time.Millisecond)
	require.Zero(t, s.pending.Len())
	require.Empty(t, scenario1a.req.successCh)
	require.ErrorIs(t, <-scenario1a.req.errCh, context.Canceled)
}

func TestModelClosePendingBlocksLoad(t *testing.T) {
	s := &Scheduler{}
	const key = "gemma4:26b-optiq"
	if s.modelClosePending(key) {
		t.Fatal("close pending with no unload")
	}
	s.modelClosing = map[string]chan struct{}{key: make(chan struct{})}
	if !s.modelClosePending(key) {
		t.Fatal("unload did not count as pending")
	}
	if s.modelClosePending("other") {
		t.Fatal("unrelated model counted as pending")
	}
}

func TestWaitUntilReadyRejectsExitedRunner(t *testing.T) {
	runner := &runnerRef{llama: &mockLlm{exited: true}}
	err := runner.waitUntilReady(context.Background())
	if !errors.Is(err, errRunnerExited) {
		t.Fatalf("waitUntilReady() = %v, want exited runner", err)
	}
	if !runner.subprocessExited() {
		t.Fatal("subprocessExited() = false, want true")
	}

	live := &runnerRef{llama: &mockLlm{}}
	if err := live.waitUntilReady(context.Background()); err != nil {
		t.Fatalf("live runner: %v", err)
	}
	if live.subprocessExited() {
		t.Fatal("live runner reported exited")
	}
}

type mockLlm struct {
	modelPath         string
	pingResp          error
	waitResp          error
	completionResp    error
	embeddingResp     []float32
	embeddingRespErr  error
	tokenizeResp      []int
	tokenizeRespErr   error
	detokenizeResp    string
	detonekizeRespErr error
	closeResp         error
	closeCalled       bool
	parkCalled        bool
	closeBlock        chan struct{} // if set, Close waits until closed (hang regression tests)
	waitGate          chan struct{} // if set, WaitUntilRunning blocks until closed
	exited            bool
	vramSize          uint64
	totalSize         uint64
	vramByGPU         map[ml.DeviceID]uint64
	contextLength     int
}

func (s *mockLlm) ModelPath() string {
	return s.modelPath
}

func (s *mockLlm) Load(ctx context.Context, sytemInfo ml.SystemInfo, gpus []ml.DeviceInfo, requireFull bool) ([]ml.DeviceID, error) {
	if requireFull {
		if len(gpus) == 0 {
			slog.Info("mockLlm.Load CPU based load")
			return nil, nil
		}
		for _, g := range gpus {
			if g.FreeMemory >= s.vramSize {
				return []ml.DeviceID{g.DeviceID}, nil
			}
		}

		return nil, llm.ErrLoadRequiredFull
	}
	gpuIDs := make([]ml.DeviceID, len(gpus))
	for i := range gpus {
		gpuIDs[i] = gpus[i].DeviceID
	}
	return gpuIDs, nil
}
func (s *mockLlm) Exited() bool { return s.exited }

func (s *mockLlm) Ping(ctx context.Context) error { return s.pingResp }
func (s *mockLlm) WaitUntilRunning(ctx context.Context) error {
	if s.waitGate != nil {
		select {
		case <-s.waitGate:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	return s.waitResp
}
func (s *mockLlm) Completion(ctx context.Context, req llm.CompletionRequest, fn func(llm.CompletionResponse)) error {
	return s.completionResp
}

func (s *mockLlm) ApplyChatTemplate(ctx context.Context, req llm.ChatRequest) (string, error) {
	return "", nil
}

func (s *mockLlm) Embedding(ctx context.Context, input string) ([]float32, int, error) {
	return s.embeddingResp, 0, s.embeddingRespErr
}

func (s *mockLlm) Tokenize(ctx context.Context, content string) ([]int, error) {
	return s.tokenizeResp, s.tokenizeRespErr
}

func (s *mockLlm) Detokenize(ctx context.Context, tokens []int) (string, error) {
	return s.detokenizeResp, s.detonekizeRespErr
}

func (s *mockLlm) ParkKV(ctx context.Context) error {
	s.parkCalled = true
	return nil
}

func (s *mockLlm) Close() error {
	if s.closeBlock != nil {
		<-s.closeBlock
	}
	s.closeCalled = true
	return s.closeResp
}
func (s *mockLlm) MemorySize() (uint64, uint64)                       { return s.totalSize, s.vramSize }
func (s *mockLlm) VRAMByGPU(id ml.DeviceID) uint64                    { return s.vramByGPU[id] }
func (s *mockLlm) Pid() int                                           { return -1 }
func (s *mockLlm) GetPort() int                                       { return -1 }
func (s *mockLlm) GetDeviceInfos(ctx context.Context) []ml.DeviceInfo { return nil }
func (s *mockLlm) HasExited() bool                                    { return false }
func (s *mockLlm) GetActiveDeviceIDs() []ml.DeviceID                  { return nil }
func (s *mockLlm) ContextLength() int {
	if s.contextLength > 0 {
		return s.contextLength
	}
	return 0
}

func TestShutdownUnloadParksInUseRunner(t *testing.T) {
	s := InitScheduler(context.Background())
	mock := &mockLlm{}
	runner := &runnerRef{
		model:     &Model{Name: "gemma4:26b-optiq", ModelPath: "/fake/gemma"},
		modelPath: "/fake/gemma",
		modelKey:  "gemma",
		llama:     mock,
		pid:       1,
	}
	runner.refCount = 1
	s.loadedMu.Lock()
	s.loaded["gemma"] = runner
	s.loadedMu.Unlock()

	s.unloadForShutdown()

	if !mock.parkCalled {
		t.Fatal("in-use runner was not parked on shutdown")
	}
	if !mock.closeCalled {
		t.Fatal("in-use runner was not closed on shutdown")
	}
	s.loadedMu.Lock()
	_, still := s.loaded["gemma"]
	s.loadedMu.Unlock()
	if still {
		t.Fatal("runner stayed loaded after shutdown unload")
	}
}

// TestImageGenRunnerCanBeEvicted verifies that an image generation model
// loaded in the scheduler can be evicted when idle.
func TestImageGenRunnerCanBeEvicted(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	// Simulate an image gen runner already loaded
	imageGenRunner := &runnerRef{
		model:           &Model{Name: "z-image", ModelPath: "/fake/image/model"},
		modelPath:       "/fake/image/model",
		llama:           &mockLlm{vramSize: 21 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{}},
		sessionDuration: 5 * time.Millisecond,
		refCount:        0, // idle
	}

	s.loadedMu.Lock()
	s.loaded["/fake/image/model"] = imageGenRunner
	s.loadedMu.Unlock()

	// Verify the image gen runner is loaded
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 1)
	s.loadedMu.Unlock()

	// findRunnerToUnload should find the idle image gen runner
	runner := s.findRunnerToUnload()
	require.NotNil(t, runner)
	require.Equal(t, "/fake/image/model", runner.modelPath)
}

// TestImageGenSchedulerCoexistence verifies that image generation models
// can coexist with language models in the scheduler and VRAM is tracked correctly.
func TestImageGenSchedulerCoexistence(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 500*time.Millisecond)
	defer done()

	s := InitScheduler(ctx)
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	// Load both an imagegen runner and a language model runner
	imageGenRunner := &runnerRef{
		model:           &Model{Name: "flux", ModelPath: "/fake/flux/model"},
		modelPath:       "/fake/flux/model",
		llama:           &mockLlm{vramSize: 8 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{{Library: "Metal"}: 8 * format.GigaByte}},
		sessionDuration: 10 * time.Millisecond,
		numParallel:     1,
		refCount:        0,
	}

	langModelRunner := &runnerRef{
		model:           &Model{Name: "llama3", ModelPath: "/fake/llama3/model"},
		modelPath:       "/fake/llama3/model",
		llama:           &mockLlm{vramSize: 4 * format.GigaByte, vramByGPU: map[ml.DeviceID]uint64{{Library: "Metal"}: 4 * format.GigaByte}},
		sessionDuration: 10 * time.Millisecond,
		numParallel:     1,
		refCount:        0,
	}

	s.loadedMu.Lock()
	s.loaded["/fake/flux/model"] = imageGenRunner
	s.loaded["/fake/llama3/model"] = langModelRunner
	s.loadedMu.Unlock()

	// Verify both are loaded
	s.loadedMu.Lock()
	require.Len(t, s.loaded, 2)
	require.NotNil(t, s.loaded["/fake/flux/model"])
	require.NotNil(t, s.loaded["/fake/llama3/model"])
	s.loadedMu.Unlock()

	// Verify updateFreeSpace accounts for both
	gpus := []ml.DeviceInfo{
		{
			DeviceID:    ml.DeviceID{Library: "Metal"},
			TotalMemory: 24 * format.GigaByte,
			FreeMemory:  24 * format.GigaByte,
		},
	}
	s.updateFreeSpace(gpus)

	// Free memory should be reduced by both models
	expectedFree := uint64(24*format.GigaByte) - uint64(8*format.GigaByte) - uint64(4*format.GigaByte)
	require.Equal(t, expectedFree, gpus[0].FreeMemory)
}

// TestSchedPopPreferringLoadedModel runs queued work for a loaded model before the FIFO head.
func TestSchedPopPreferringLoadedModel(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "1")

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	a := newScenarioRequest(t, ctx, "prefer-model-a", 10, &api.Duration{Duration: 0}, nil)
	b := newScenarioRequest(t, ctx, "prefer-model-b", 11, &api.Duration{Duration: 0}, nil)
	a2 := newScenarioRequest(t, ctx, "prefer-model-a2", 10, &api.Duration{Duration: 0}, nil)
	a2.req.model = a.req.model

	s.newServerFn = a.newServer
	require.True(t, s.pending.Push(a.req))
	s.Run(ctx)
	select {
	case resp := <-a.req.successCh:
		require.Equal(t, a.srv, resp.llama)
	case err := <-a.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout loading model A")
	}

	// Head is B but A2 should dequeue first via PopPreferringKeys.
	s.newServerFn = b.newServer
	require.True(t, s.pending.Push(b.req))
	require.True(t, s.pending.Push(a2.req))

	a2Done := make(chan *runnerRef, 1)
	go func() {
		select {
		case resp := <-a2.req.successCh:
			a2Done <- resp
		case <-a2.req.errCh:
			a2Done <- nil
		case <-ctx.Done():
			a2Done <- nil
		}
	}()

	select {
	case resp := <-a2Done:
		require.NotNil(t, resp)
		require.Equal(t, a.srv, resp.llama)
	case <-ctx.Done():
		t.Fatal("timeout waiting for prefer-loaded request")
	}

	a.ctxDone()
	b.ctxDone()
	a2.ctxDone()
}

// TestSchedDrainSameModelBeforeEvict ensures queued same-model work runs before eviction.
func TestSchedDrainSameModelBeforeEvict(t *testing.T) {
	ctx, done := context.WithTimeout(t.Context(), 2*time.Second)
	defer done()
	t.Setenv("OLLAMA_MAX_LOADED_MODELS", "1")

	s := InitScheduler(ctx)
	s.waitForRecovery = 10 * time.Millisecond
	s.getGpuFn = getGpuFn
	s.getSystemInfoFn = getSystemInfoFn

	a := newScenarioRequest(t, ctx, "drain-model-a", 10, &api.Duration{Duration: 0}, nil)
	b := newScenarioRequest(t, ctx, "drain-model-b", 11, &api.Duration{Duration: 0}, nil)
	a2 := newScenarioRequest(t, ctx, "drain-model-a2", 10, &api.Duration{Duration: 0}, nil)
	a2.req.model = a.req.model

	s.newServerFn = a.newServer
	require.True(t, s.pending.Push(a.req))
	s.Run(ctx)
	select {
	case resp := <-a.req.successCh:
		require.Equal(t, a.srv, resp.llama)
	case err := <-a.req.errCh:
		t.Fatal(err)
	case <-ctx.Done():
		t.Fatal("timeout loading model A")
	}

	s.newServerFn = b.newServer
	require.True(t, s.pending.Push(b.req))
	require.True(t, s.pending.Push(a2.req))
	require.Equal(t, 2, s.pending.Len())

	a2Done := make(chan *runnerRef, 1)
	go func() {
		select {
		case resp := <-a2.req.successCh:
			a2Done <- resp
		case err := <-a2.req.errCh:
			t.Error(err)
			a2Done <- nil
		case <-ctx.Done():
			a2Done <- nil
		}
	}()

	select {
	case resp := <-a2Done:
		require.NotNil(t, resp)
		require.Equal(t, a.srv, resp.llama)
	case <-ctx.Done():
		t.Fatal("timeout waiting for drained same-model request")
	}

	a.ctxDone()
	b.ctxDone()
	a2.ctxDone()
}

func TestSchedulerInferenceBacklog(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := InitScheduler(ctx)
	if s.InferenceBusy() {
		t.Fatal("expected idle scheduler")
	}
	s.pending.Push(&LlmRequest{ctx: ctx, model: &Model{ModelPath: "/tmp/m"}})
	pending, active, loaded := s.InferenceBacklog()
	if pending != 1 || active != 0 || loaded != 0 {
		t.Fatalf("pending=%d active=%d loaded=%d", pending, active, loaded)
	}
	if !s.InferenceBusy() {
		t.Fatal("expected busy with pending request")
	}
}

func TestSchedulerInferenceBacklogLoadedRunners(t *testing.T) {
	t.Setenv("ZEROLLAMA_TRAINING_WAIT_GGML_LOADED", "1")
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	s := InitScheduler(ctx)
	s.loadedMu.Lock()
	s.loaded["m"] = &runnerRef{modelKey: "m"}
	s.loadedMu.Unlock()
	_, _, loaded := s.InferenceBacklog()
	if loaded != 1 {
		t.Fatalf("loaded=%d want 1", loaded)
	}
	if !s.InferenceBusy() {
		t.Fatal("expected busy with resident ggml runner")
	}
}

func TestPendingFailIfCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	req := &LlmRequest{
		ctx:   ctx,
		errCh: make(chan error, 1),
	}
	require.True(t, req.failIfCanceled())
	require.ErrorIs(t, <-req.errCh, context.Canceled)
}

func TestSchedPendingPopNextSkipsCanceled(t *testing.T) {
	ctx := t.Context()
	s := InitScheduler(ctx)

	canceledCtx, cancel := context.WithCancel(ctx)
	cancel()
	stale := &LlmRequest{
		ctx:       canceledCtx,
		model:     &Model{ModelPath: "/stale"},
		errCh:     make(chan error, 1),
		successCh: make(chan *runnerRef, 1),
	}
	live := &LlmRequest{
		ctx:       ctx,
		model:     &Model{ModelPath: "/live"},
		errCh:     make(chan error, 1),
		successCh: make(chan *runnerRef, 1),
	}
	require.True(t, s.pending.Push(stale))
	require.True(t, s.pending.Push(live))

	got := s.pendingPopNext()
	require.Same(t, live, got)
	require.Equal(t, 0, s.pending.Len())
	require.ErrorIs(t, <-stale.errCh, context.Canceled)
}
