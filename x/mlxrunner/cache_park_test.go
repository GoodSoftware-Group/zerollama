package mlxrunner

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ollama/ollama/x/mlxrunner/batch"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"github.com/ollama/ollama/x/mlxrunner/model/base"
	"github.com/ollama/ollama/x/tokenizer"
)

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "mlx-kv-park-test")
	if err != nil {
		panic(err)
	}
	os.Setenv("ZEROLLAMA_MLX_KV_PARK_DIR", dir)
	code := m.Run()
	os.RemoveAll(dir)
	os.Exit(code)
}

// gemmaOptiqParkElements is the bf16 element count of a 65975-token park.
// Full layers have 2 KV heads (attention_k_eq_v, no v_proj) at head 512.
// Sliding layers have 8 KV heads at head 256 and a 1024-token window.
func gemmaOptiqParkElements() int64 {
	full := int64(5 * 2 * 2 * 65975 * 512)
	slide := int64(25 * 2 * 8 * 1024 * 256)
	return full + slide
}

func TestGemmaOptiqFourBitFitsTightDisk(t *testing.T) {
	elements := gemmaOptiqParkElements()
	const want4 = int64(438998400)
	if got := affineQuantBytes(elements, 4); got != want4 {
		t.Fatalf("4-bit estimate %d, optiq file %d", got, want4)
	}
	// df available on 2026-12-16 10:36, after the gemma runner had exited.
	const freeNow = uint64(1660216) * 1024
	room := parkBudgetFromFree(freeNow, true)
	dense := elements * 2
	if dense <= room {
		t.Fatalf("dense %d fits room %d; the writer would skip quantize", dense, room)
	}
	if want4 > room {
		t.Fatalf("4-bit %d exceeds room %d; the park would be skipped", want4, room)
	}
}

func TestParkBudgetFromFree(t *testing.T) {
	if got := parkBudgetFromFree(0, false); got != int64(mlxKVParkFallbackBudget) {
		t.Fatalf("fallback=%d", got)
	}
	if got := parkBudgetFromFree(100<<20, true); got != 0 {
		t.Fatalf("below reserve=%d", got)
	}
	free := uint64(3400) << 20
	want := int64(free) - int64(mlxKVParkReserveBytes)
	if got := parkBudgetFromFree(free, true); got != want {
		t.Fatalf("room=%d want %d", got, want)
	}
	if got := parkBudgetFromFree(100<<30, true); got != int64(mlxKVParkMaxBytes) {
		t.Fatalf("cap=%d", got)
	}
	// After the dense prefix is on a 3.5 GiB volume, about 2 GiB is free.
	// The next write has to leave a copy of itself, or the earlier
	// checkpoint is deleted and a shorter turn prefills the session.
	const freeAfterDense = uint64(2) << 30
	room := parkBudgetFromFree(freeAfterDense, true)
	budget := parkBudgetLeavingEarlier(room, 1)
	elements := gemmaOptiqParkElements()
	denseBytes := elements * 2
	four := affineQuantBytes(elements, 4)
	if denseBytes <= budget {
		t.Fatalf("dense %d fits the replacement room %d; the earlier file would be deleted", denseBytes, budget)
	}
	if four > budget {
		t.Fatalf("4-bit %d exceeds the replacement room %d", four, budget)
	}
	left := int64(freeAfterDense) - four
	if left < four+int64(mlxKVParkReserveBytes) {
		t.Fatalf("keeping the earlier file needs %d, %d remains", four+int64(mlxKVParkReserveBytes), left)
	}
	// gemma4 26b-optiq at 65975 tokens. Dense bf16 is about 1.45 GiB.
	// The 4-bit file is about 419 MiB and fits the live budget.
	gemmaDense := denseBytes
	if four > want {
		t.Fatalf("4-bit file %d exceeds a 3.4GiB disk room %d", four, want)
	}
	// Writer budget logged on 2026-12-16 08:41. Dense still fits that room.
	// The later 10:36 room does not, which is what forces the 4-bit file.
	const roomEarlier = int64(1564872704)
	if gemmaDense > roomEarlier {
		t.Fatalf("dense %d exceeds the earlier budget %d", gemmaDense, roomEarlier)
	}
	const freeNow = uint64(1660216) * 1024
	roomNow := parkBudgetFromFree(freeNow, true)
	if gemmaDense <= roomNow {
		t.Fatalf("dense %d fits the current room %d", gemmaDense, roomNow)
	}
	if four > roomNow {
		t.Fatalf("4-bit %d exceeds the current room %d", four, roomNow)
	}
}

// A serve restarted from another shell has a different TMPDIR. The park
// file has to stay beside the models or that process misses it and
// cold-prefills the session.
func TestParkDirIgnoresTempDir(t *testing.T) {
	models := filepath.Join(t.TempDir(), "models")
	t.Setenv("OLLAMA_MODELS", models)
	t.Setenv("ZEROLLAMA_MLX_KV_PARK_DIR", "")
	t.Setenv("TMPDIR", filepath.Join(t.TempDir(), "login-a"))
	first := mlxKVParkDir("gemma4:26b-optiq")
	t.Setenv("TMPDIR", filepath.Join(t.TempDir(), "login-b"))
	second := mlxKVParkDir("gemma4:26b-optiq")
	if first != second {
		t.Fatalf("temp change moved the park file: %s vs %s", first, second)
	}
	root := filepath.Join(filepath.Dir(models), "mlx-kv")
	if !strings.HasPrefix(first, root+string(os.PathSeparator)) {
		t.Fatalf("park %s is not under %s", first, root)
	}
}

// The 06:29 load was about four hours after the runner's keep-alive
// expired. A file that only lives as long as the process is already gone
// by then, and that load cold-prefills the session.
func TestParkFileSurvivesTheMorningGap(t *testing.T) {
	const model = "park-ttl-morning-gap"
	dir := mlxKVParkDir(model)
	t.Cleanup(func() { os.RemoveAll(dir) })
	write := func(age time.Duration) {
		t.Helper()
		if err := os.MkdirAll(dir, 0o700); err != nil {
			t.Fatal(err)
		}
		body, err := json.Marshal(kvParkFile{
			Version: mlxKVParkVersion,
			Model:   model,
			Offset:  1,
			Tokens:  []int32{1},
			Created: time.Now().Add(-age).UTC(),
		})
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "park.json"), body, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(5 * time.Hour)
	sweepExpiredKVParks(time.Now())
	if _, err := os.Stat(filepath.Join(dir, "park.json")); err != nil {
		t.Fatalf("5h park was swept: %v", err)
	}
	write(25 * time.Hour)
	sweepExpiredKVParks(time.Now())
	if _, err := os.Stat(filepath.Join(dir, "park.json")); !os.IsNotExist(err) {
		t.Fatalf("day-old park still present: %v", err)
	}
}

func TestParkTokenSpan(t *testing.T) {
	tokens, ok := parkTokenSpan([]int32{1, 2, 3, 4}, 3, 0)
	if !ok || len(tokens) != 3 || tokens[2] != 3 {
		t.Fatalf("tokens=%v ok=%v", tokens, ok)
	}
	tokens, ok = parkTokenSpan([]int32{10, 11, 12, 13, 14}, 4, 1)
	if !ok || len(tokens) != 5 || tokens[4] != 14 {
		t.Fatalf("lookahead tokens=%v ok=%v", tokens, ok)
	}
	if _, ok := parkTokenSpan([]int32{1, 2}, 3, 0); ok {
		t.Fatal("offset past the prompt must not park")
	}
	if _, ok := parkTokenSpan([]int32{1, 2, 3, 4}, 4, 1); ok {
		t.Fatal("look-ahead past the prompt must not park")
	}
	if _, ok := parkTokenSpan(nil, 1, 0); ok {
		t.Fatal("empty prompt must not park")
	}
}

func TestParkTrieEdgeMatchesCacheOffset(t *testing.T) {
	c := &kvCache{draftLookahead: 1}
	tokens, ok := parkTokenSpan([]int32{10, 11, 12, 13, 14}, 4, c.draftLookahead)
	if !ok {
		t.Fatal("span")
	}
	keys := c.key(tokens)
	if len(keys) != 4 {
		t.Fatalf("keys=%d", len(keys))
	}
	root := &trieNode{}
	node := root.appendChild(keys, 4)
	if node.startOffset() != 0 || node.endOffset != 4 {
		t.Fatalf("span %d-%d", node.startOffset(), node.endOffset)
	}
	if len(tokens[:4]) != 4 {
		t.Fatal("session prefix must stop at the cache offset")
	}
}

func TestParkQuantShrinksBF16(t *testing.T) {
	data := make([]float32, 2*64)
	for i := range data {
		data[i] = float32(i%17) * 0.1
	}
	a := mlx.FromValues(data, 1, 1, 2, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(a)
	dense := int64(a.NumBytes() * 2)
	layers := []kvParkLayer{{Kind: "kv", Keys: "k", Values: "v", Offset: 2}}
	arrays := map[string]*mlx.Array{"k": a, "v": a}
	n, ok := shrinkParkToBudget(layers, arrays, dense-1)
	if !ok {
		t.Fatalf("shrink failed bytes=%d dense=%d", n, dense)
	}
	if layers[0].Bits != mlxKVParkQuantBits || n >= dense {
		t.Fatalf("bits=%d bytes=%d dense=%d", layers[0].Bits, n, dense)
	}
	if _, still := arrays["k"]; still {
		t.Fatal("dense key still scheduled for the park file")
	}
	if arrays[layers[0].Keys] == nil || arrays[layers[0].KScales] == nil {
		t.Fatalf("quantized tensors missing: %+v", layers[0])
	}
}

// gemma4 26b-optiq parks five full-attention prefixes and twenty-five sliding
// windows. The quantize overhead (scales and biases) has to leave that file
// under the free-space budget, or the write is skipped and the next process
// cold-prefills.
func TestGemmaParkQuantFitsBudget(t *testing.T) {
	runtime.LockOSThread()
	measure := func(heads, seq, head int) (dense, quant int64) {
		t.Helper()
		n := heads * seq * head
		data := make([]float32, n)
		for i := range data {
			data[i] = float32((i%19)-9) * 0.02
		}
		a := mlx.FromValues(data, 1, heads, seq, head).AsType(mlx.DTypeBFloat16)
		mlx.Eval(a)
		layer := kvParkLayer{Kind: "kv", Keys: "k", Values: "v"}
		arrays := map[string]*mlx.Array{"k": a, "v": a}
		if !quantizeParkLayer(arrays, &layer) {
			t.Fatal("quantize")
		}
		return int64(a.NumBytes()) * 2, parkArrayBytes(arrays)
	}
	_, q512 := measure(2, 64, 512)
	_, q256 := measure(8, 64, 256)
	// Sample seq is 64. Full layers are 2 KV heads at 65975 tokens.
	// Sliding windows are 8 KV heads at 1024.
	full := q512*5*65975/64 + q256*25*1024/64
	// /tmp while the 65k session is resident has been about 1.9–2.3 GiB free.
	const liveFree = uint64(1900) << 20
	room := parkBudgetFromFree(liveFree, true)
	if full > room {
		t.Fatalf("gemma park %d exceeds budget %d at %d free", full, room, liveFree)
	}
}

// An oversized 8-head full-attention prefix does not fit a 1.7 GiB disk.
// optiq's full layers have 2 KV heads, so this is the fallback path, not
// the file the 65975-token session writes. 3-bit or 2-bit has to fit, and
// the bytes that land on disk have to load back at the same offset.
func TestGemmaParkNarrowsWhenFourBitExceedsBudget(t *testing.T) {
	runtime.LockOSThread()
	parkAlwaysQuantize = false
	scale := func(bits int) int64 {
		t.Helper()
		return gemmaParkQuantBytes(t, bits, 8, 64, 512)*5*65975/64 +
			gemmaParkQuantBytes(t, bits, 8, 64, 256)*25*1024/64
	}
	full4 := scale(4)
	full3 := scale(3)
	full2 := scale(2)
	elements := int64(5*2*8*65975*512) + int64(25*2*8*1024*256)
	if est := affineQuantBytes(elements, 4); est < full4 {
		t.Fatalf("4-bit estimate %d is under the measured file %d", est, full4)
	}
	if est := affineQuantBytes(elements, 3); est < full3 {
		t.Fatalf("3-bit estimate %d is under the measured file %d", est, full3)
	}
	const tightFree = uint64(1700) << 20
	room := parkBudgetFromFree(tightFree, true)
	if full4 <= room {
		t.Fatalf("4-bit %d fits room %d; tight-disk fallback is untested", full4, room)
	}
	fit := full3
	wantBits := 3
	if full3 > room {
		fit = full2
		wantBits = 2
	}
	if fit > room {
		t.Fatalf("no narrower park fits room %d: 4=%d 3=%d 2=%d", room, full4, full3, full2)
	}

	const seq = 64
	k, v := gemmaHeadPair(t, 1, seq, 64, 0.04)
	layers := []kvParkLayer{{Kind: "kv", Offset: seq, Keys: "l0_k", Values: "l0_v"}}
	arrays := map[string]*mlx.Array{layers[0].Keys: k, layers[0].Values: v}
	wide := gemmaParkQuantBytes(t, 4, 1, seq, 64)
	narrow := gemmaParkQuantBytes(t, wantBits, 1, seq, 64)
	if narrow >= wide {
		t.Fatalf("bits %d size %d is not under 4-bit %d", wantBits, narrow, wide)
	}
	n, ok := shrinkParkToBudget(layers, arrays, narrow)
	if !ok || layers[0].Bits != wantBits || n > narrow {
		t.Fatalf("shrink ok=%v bits=%d bytes=%d budget=%d", ok, layers[0].Bits, n, narrow)
	}
	assertParkRoundTrip(t, "park-gemma-narrow", layers[0], arrays, func() cache.Cache {
		return cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	}, seq)
}

func gemmaParkQuantBytes(t *testing.T, bits, heads, seq, head int) int64 {
	t.Helper()
	k, v := gemmaHeadPair(t, heads, seq, head, 0.03)
	layer := kvParkLayer{Kind: "kv", Keys: "k", Values: "v"}
	arrays := map[string]*mlx.Array{layer.Keys: k, layer.Values: v}
	if !quantizeParkLayerBits(arrays, &layer, bits) || layer.Bits != bits {
		t.Fatalf("quantize bits=%d heads=%d seq=%d head=%d", bits, heads, seq, head)
	}
	return parkArrayBytes(arrays)
}

func TestQuantizedParkRestoresOffset(t *testing.T) {
	const seq = 64
	data := make([]float32, seq*64)
	for i := range data {
		data[i] = float32((i%23)-11) * 0.05
	}
	k := mlx.FromValues(append([]float32{}, data...), 1, 1, seq, 64).AsType(mlx.DTypeBFloat16)
	v := mlx.FromValues(append([]float32{}, data...), 1, 1, seq, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k, v)
	src := cache.NewKVCache()
	if !src.InstallPark(k, v, seq) {
		t.Fatal("install source")
	}
	ek, ev, off, ok := src.ExportPark()
	if !ok || off != seq {
		t.Fatalf("export ok=%v off=%d", ok, off)
	}
	layer := kvParkLayer{Kind: "kv", Offset: off, Keys: "l0_k", Values: "l0_v"}
	arrays := map[string]*mlx.Array{layer.Keys: ek, layer.Values: ev}
	if !quantizeParkLayer(arrays, &layer) {
		t.Fatal("quantize")
	}
	assertParkRoundTrip(t, "park-quant-roundtrip-kv", layer, arrays, func() cache.Cache { return cache.NewKVCache() }, seq)

	const win, abs = 32, 96
	rdata := make([]float32, win*64)
	for i := range rdata {
		rdata[i] = float32((i%19)-9) * 0.07
	}
	rk := mlx.FromValues(append([]float32{}, rdata...), 1, 1, win, 64).AsType(mlx.DTypeBFloat16)
	rv := mlx.FromValues(append([]float32{}, rdata...), 1, 1, win, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(rk, rv)
	rot := cache.NewRotatingKVCache(win)
	if !rot.InstallPark(rk, rv, abs, win) {
		t.Fatal("install rotating source")
	}
	rek, rev, roff, idx, rok := rot.ExportPark()
	if !rok || roff != abs {
		t.Fatalf("rotating export ok=%v off=%d idx=%d", rok, roff, idx)
	}
	rlayer := kvParkLayer{Kind: "rotating", Offset: roff, Idx: idx, Keys: "l0_k", Values: "l0_v"}
	rarrays := map[string]*mlx.Array{rlayer.Keys: rek, rlayer.Values: rev}
	if !quantizeParkLayer(rarrays, &rlayer) {
		t.Fatal("quantize rotating")
	}
	assertParkRoundTrip(t, "park-quant-roundtrip-rot", rlayer, rarrays, func() cache.Cache { return cache.NewRotatingKVCache(win) }, abs)
}

// Sliding layers use 8 KV heads at head 256. Full attention uses head 512.
// A 4-bit park of those shapes has to come back at the absolute token
// offset, which is longer than the sliding window.
func TestGemmaHeadParkRestoresOffset(t *testing.T) {
	const heads, win, abs = 8, 32, 96
	slideK, slideV := gemmaHeadPair(t, heads, win, 256, 0.03)
	rot := cache.NewRotatingKVCacheWithQuant(win, cache.DenseKVQuantConfig())
	defer rot.Free()
	if !rot.InstallPark(slideK, slideV, abs, win) {
		t.Fatal("install sliding source")
	}
	rk, rv, roff, idx, ok := rot.ExportPark()
	if !ok || roff != abs || idx != win {
		t.Fatalf("sliding export ok=%v off=%d idx=%d", ok, roff, idx)
	}
	rlayer := kvParkLayer{Kind: "rotating", Offset: roff, Idx: idx, Keys: "l0_k", Values: "l0_v"}
	rarrays := map[string]*mlx.Array{rlayer.Keys: rk, rlayer.Values: rv}
	if !quantizeParkLayer(rarrays, &rlayer) {
		t.Fatal("quantize sliding")
	}
	assertParkRoundTrip(t, "park-gemma-head-sliding", rlayer, rarrays, func() cache.Cache {
		return cache.NewRotatingKVCacheWithQuant(win, cache.DenseKVQuantConfig())
	}, abs)

	fullK, fullV := gemmaHeadPair(t, heads, abs, 512, 0.05)
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer dense.Free()
	if !dense.InstallPark(fullK, fullV, abs) {
		t.Fatal("install full source")
	}
	dk, dv, doff, ok := dense.ExportPark()
	if !ok || doff != abs {
		t.Fatalf("full export ok=%v off=%d", ok, doff)
	}
	dlayer := kvParkLayer{Kind: "kv", Offset: doff, Keys: "l0_k", Values: "l0_v"}
	darrays := map[string]*mlx.Array{dlayer.Keys: dk, dlayer.Values: dv}
	if !quantizeParkLayer(darrays, &dlayer) {
		t.Fatal("quantize full")
	}
	assertParkRoundTrip(t, "park-gemma-head-full", dlayer, darrays, func() cache.Cache {
		return cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	}, abs)
}

func gemmaHeadPair(t *testing.T, heads, seq, head int, base float32) (*mlx.Array, *mlx.Array) {
	t.Helper()
	n := heads * seq * head
	ks := make([]float32, n)
	vs := make([]float32, n)
	for i := range ks {
		ks[i] = base + float32((i%17)-8)*0.01
		vs[i] = base*0.5 + float32((i%13)-6)*0.02
	}
	k := mlx.FromValues(ks, 1, heads, seq, head).AsType(mlx.DTypeBFloat16)
	v := mlx.FromValues(vs, 1, heads, seq, head).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k, v)
	return k, v
}

func assertParkRoundTrip(t *testing.T, model string, layer kvParkLayer, arrays map[string]*mlx.Array, dst func() cache.Cache, want int) {
	t.Helper()
	tokens := make([]int32, layer.Offset)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	meta := kvParkFile{
		Version:        mlxKVParkVersion,
		Model:          model,
		PromptCacheKey: "k",
		Tokens:         tokens,
		Offset:         layer.Offset,
		Created:        time.Now(),
		Layers:         []kvParkLayer{layer},
	}
	t.Cleanup(func() { os.RemoveAll(mlxKVParkDir(model)) })
	if err := writeKVPark(model, meta, arrays); err != nil {
		t.Fatal(err)
	}
	got, tensors, err := readKVPark(model)
	if err != nil || got == nil || tensors == nil {
		t.Fatalf("read: %v", err)
	}
	defer tensors.Free()
	cacheLayer := dst()
	if err := installParkLayer(cacheLayer, got.Layers[0], tensors); err != nil {
		t.Fatal(err)
	}
	if cacheLayer.Offset() != want {
		t.Fatalf("restored offset %d want %d", cacheLayer.Offset(), want)
	}
}

func TestSessionCloseIsIdempotent(t *testing.T) {
	c := &kvCache{caches: []cache.Cache{&parkOffsetCache{off: 4}}}
	c.ensureRoot()
	leaf := c.root.appendChild(c.key([]int32{1, 2, 3, 4}), 4)
	c.activePath = []*trieNode{c.root, leaf}
	s := &cacheSession{
		cache:          c,
		inputs:         []int32{1, 2, 3, 4},
		promptCacheKey: "k",
		caches:         c.caches,
	}
	s.close()
	if len(c.lastSessionInputs) != 4 || !s.closed {
		t.Fatalf("inputs=%d closed=%v", len(c.lastSessionInputs), s.closed)
	}
	c.lastSessionInputs = []int32{9}
	s.close()
	if len(c.lastSessionInputs) != 1 || c.lastSessionInputs[0] != 9 {
		t.Fatal("second close ran")
	}
}

func TestGrowNumCtxRaisesSoftLimit(t *testing.T) {
	c := &Client{}
	c.softContextLength = 81920
	c.contextLength.Store(81920)
	if err := c.GrowNumCtx(context.Background(), 262144); err != nil {
		t.Fatal(err)
	}
	if c.ContextLength() != 262144 {
		t.Fatalf("context = %d", c.ContextLength())
	}
	c.mu.Lock()
	soft := c.softContextLength
	c.mu.Unlock()
	if soft != 262144 {
		t.Fatalf("soft = %d", soft)
	}
	if err := c.GrowNumCtx(context.Background(), 4096); err != nil {
		t.Fatal(err)
	}
	if c.ContextLength() != 262144 {
		t.Fatalf("shrink context = %d", c.ContextLength())
	}
}

// parkOffsetCache is a KV layer that only reports its token offset. Resume
// tests use it so a restored prefix can be checked without Metal.
type parkOffsetCache struct {
	off      int
	freed    int
	restored int
}

func (c *parkOffsetCache) State() []*mlx.Array         { return nil }
func (c *parkOffsetCache) Free()                       { c.freed++ }
func (c *parkOffsetCache) Offset() int                 { return c.off }
func (c *parkOffsetCache) Snapshot(int) cache.Snapshot { return nil }
func (c *parkOffsetCache) PrepareSnapshots([]int)      {}
func (c *parkOffsetCache) TakeSnapshots() []cache.Snapshot {
	return nil
}
func (c *parkOffsetCache) Restore(cache.Snapshot, int) bool {
	c.restored++
	return false
}
func (c *parkOffsetCache) Merge(cache.Snapshot, cache.Snapshot) cache.Snapshot {
	return nil
}
func (c *parkOffsetCache) Split(snapshot cache.Snapshot, _ int) (cache.Snapshot, cache.Snapshot) {
	return nil, snapshot
}

type parkMarkerSnap struct{}

func (parkMarkerSnap) Size() int                    { return 1 }
func (parkMarkerSnap) SetMaterializeHook(func(int)) {}
func (parkMarkerSnap) Close()                       {}

// A reload installs one trie edge and the live KV at that offset, with no
// interior snapshots. The next Hermes turn appends tokens. That must prefill
// the tail, not the whole prompt.
func TestRestoredPrefixExtendsWithoutSnapshots(t *testing.T) {
	const off = 65974
	prompt := make([]int32, off)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	next := append(append([]int32{}, prompt...), 9, 8, 7)

	c := &kvCache{}
	c.caches = []cache.Cache{&parkOffsetCache{off: off}}
	c.ensureRoot()
	leaf := c.root.appendChild(c.key(prompt), off)
	leaf.user = true
	leaf.promptCacheKey = "hermes:20260922_223259_a963cf0f"
	c.activePath = []*trieNode{c.root, leaf}
	c.lastPromptCacheKey = leaf.promptCacheKey
	c.lastSessionInputs = append([]int32{}, prompt...)

	session, ok := c.tryExtendLiveSession(1024, next)
	if !ok {
		t.Fatal("restored prefix was treated as a cold miss")
	}
	if session.cachedPrefix != off || len(session.remaining) != 3 {
		t.Fatalf("cached=%d tail=%d", session.cachedPrefix, len(session.remaining))
	}
}

// Generated tokens extend the trie past the prompt. Park must rewind to the
// last snapshot at or before the prompt, not give up because the leaf is longer.
func TestParkOffsetStopsBeforeGeneratedTail(t *testing.T) {
	root := &trieNode{}
	n2048 := &trieNode{
		parent:    root,
		endOffset: 2048,
		tokens:    make([]trieKey, 2048),
		snapshots: []cache.Snapshot{parkMarkerSnap{}},
	}
	nPrompt := &trieNode{
		parent:    n2048,
		endOffset: 65974,
		tokens:    make([]trieKey, 65974-2048),
		snapshots: []cache.Snapshot{parkMarkerSnap{}},
	}
	nGen := &trieNode{
		parent:    nPrompt,
		endOffset: 66227,
		tokens:    make([]trieKey, 66227-65974),
		snapshots: []cache.Snapshot{parkMarkerSnap{}},
	}
	root.children = []*trieNode{n2048}
	n2048.children = []*trieNode{nPrompt}
	nPrompt.children = []*trieNode{nGen}
	path := []*trieNode{root, n2048, nPrompt, nGen}

	gotPath, off, ok := bestRestorableOffset(trimPathToOffset(path, 65975), 65975)
	if !ok || off != 65974 {
		t.Fatalf("park offset=%d ok=%v path=%d", off, ok, len(gotPath))
	}
}

// A tail edit inside the one restored edge has no snapshot. Treating the
// numeric LCP as a restore point freed the resident prefix and then failed.
func TestParkFileCoversNearPrefix(t *testing.T) {
	tokens := make([]int32, 100)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	meta := &kvParkFile{
		PromptCacheKey: "hermes:sess",
		Offset:         80,
		Tokens:         append([]int32{}, tokens[:80]...),
		Created:        time.Now(),
	}
	if !parkFileCovers(meta, "hermes:sess", tokens, 100) {
		t.Fatal("a small extension should keep the parked file")
	}
	if parkFileCovers(meta, "hermes:sess", tokens, 80+mlxKVParkRewriteGap) {
		t.Fatal("a grown prefix should rewrite the file")
	}
	diverged := append([]int32{}, tokens...)
	diverged[0] = 9
	if parkFileCovers(meta, "hermes:sess", diverged, 90) {
		t.Fatal("a diverged prefix should rewrite the file")
	}
	if !parkFileKeepsLonger(meta, "hermes:sess", tokens, 40, 0) {
		t.Fatal("a partial prefill of the same prompt should keep the longer file")
	}
	if parkFileKeepsLonger(meta, "hermes:sess", diverged, 40, 0) {
		t.Fatal("a diverged prompt should replace the file")
	}
	if !parkFileKeepsLonger(meta, "other-session", tokens[:20], 16, 0) {
		t.Fatal("a shorter different session should not replace the longer file")
	}
	if parkFileKeepsLonger(meta, "other-session", tokens, 73, 0) {
		t.Fatal("a different key a stub ahead must not block this session")
	}
	if !parkFileKeepsLonger(meta, "hermes:sess", tokens, 73, 0) {
		t.Fatal("the same session still keeps a file a few tokens ahead")
	}
	if parkFileKeepsLonger(meta, "hermes:sess", tokens, 80, 0) {
		t.Fatal("a turn that reached the parked offset should not take the longer-file path")
	}
	if parkFileKeepsLonger(meta, "hermes:sess", tokens, 40, 70) {
		t.Fatal("a file past the stable prefix must not be kept")
	}
	if !parkFileKeepsLonger(meta, "hermes:sess", tokens, 40, 80) {
		t.Fatal("a file that stops at the stable prefix is still the longer prefix")
	}
	agent := &kvParkFile{
		PromptCacheKey: "hermes:20260922_223259_a963cf0f",
		Offset:         40,
		Tokens:         append([]int32{}, tokens[:40]...),
		Created:        time.Now(),
	}
	longerOther := make([]int32, 80)
	for i := range longerOther {
		longerOther[i] = int32(5000 + i)
	}
	if !parkFileKeepsLonger(agent, "aux:digest:6270b44764f80089", longerOther, 80, 0) {
		t.Fatal("a longer different key must not replace the dated agent park")
	}
	if parkFileKeepsLonger(agent, "hermes:20260922_223259_a963cf0f", tokens, 80, 0) {
		t.Fatal("the same agent session should replace its park when the prompt grew")
	}
	digest := &kvParkFile{
		PromptCacheKey: "bg:digest:6270b44764f80089",
		Offset:         16,
		Tokens:         append([]int32{}, tokens[:16]...),
		Created:        time.Now(),
	}
	if parkFileKeepsLonger(digest, "hermes:20260922_223259_a963cf0f", tokens, 80, 0) {
		t.Fatal("a dated agent session must replace a short digest park")
	}
	agent.Created = time.Now().Add(-2 * mlxKVParkTTL)
	if parkFileKeepsLonger(agent, "aux:digest:6270b44764f80089", longerOther, 80, 0) {
		t.Fatal("an expired agent park may be replaced")
	}
	meta.Created = time.Now().Add(-2 * mlxKVParkTTL)
	if !parkFileCovers(meta, "hermes:sess", tokens, 100) {
		t.Fatal("an expired file that still matches must be refreshed, not rewritten")
	}
	if !parkFileKeepsLonger(meta, "hermes:sess", tokens, 40, 0) {
		t.Fatal("the same session must keep an expired longer file")
	}
	if parkFileKeepsLonger(meta, "other-session", tokens[:20], 16, 0) {
		t.Fatal("an expired different session may be replaced")
	}
}

func TestBestRestorableOffsetDoesNotInventATarget(t *testing.T) {
	root := &trieNode{}
	leaf := &trieNode{parent: root, endOffset: 65974, tokens: make([]trieKey, 65974)}
	root.children = []*trieNode{leaf}
	_, off, ok := bestRestorableOffset([]*trieNode{root, leaf}, 65000)
	if ok || off != 0 {
		t.Fatalf("invented restore offset=%d ok=%v", off, ok)
	}
}

type parkSlidingModel struct{}

func (parkSlidingModel) Forward(*batch.Batch, []cache.Cache) *mlx.Array { return nil }
func (parkSlidingModel) Unembed(*mlx.Array) *mlx.Array                  { return nil }
func (parkSlidingModel) NumLayers() int                                 { return 1 }
func (parkSlidingModel) Tokenizer() *tokenizer.Tokenizer                { return nil }
func (parkSlidingModel) MaxContextLength() int                          { return 131072 }
func (parkSlidingModel) LoadWeights(map[string]*mlx.Array) error        { return nil }
func (parkSlidingModel) SlidingWindowSize() int                         { return 1024 }

// Load-time restore can fail and leave the buffer empty. The next keyed turn
// must install the parked prefix and prefill only the tail.
func TestBeginReloadsParkWhenLivePrefixIsGone(t *testing.T) {
	const off = 128
	prompt := make([]int32, off)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	next := append(append([]int32{}, prompt...), 7, 8)
	layer := &parkOffsetCache{}
	c := &kvCache{caches: []cache.Cache{layer}}
	var calls int
	c.reinstallPark = func(inputs []int32, key string) bool {
		calls++
		if key != "hermes:sess" || longestCommonPrefix(inputs, prompt) < off {
			return false
		}
		layer.off = off
		c.ensureRoot()
		leaf := c.root.appendChild(c.key(prompt), off)
		leaf.user = true
		leaf.promptCacheKey = key
		c.activePath = []*trieNode{c.root, leaf}
		c.lastPromptCacheKey = key
		c.lastSessionInputs = append([]int32{}, prompt...)
		return true
	}
	session := c.begin(parkSlidingModel{}, next, "hermes:sess", false)
	if calls != 1 {
		t.Fatalf("reinstall calls=%d", calls)
	}
	if session == nil || !session.fastPath || session.cachedPrefix != off || len(session.remaining) != 2 {
		t.Fatalf("session=%+v", session)
	}
	if layer.freed != 0 || layer.restored != 0 {
		t.Fatalf("freed=%d restored=%d", layer.freed, layer.restored)
	}
}

// Park rewinds onto the prompt snapshot, which is one token short of the
// prompt close() recorded. The next turn has to prefill that gap and the
// new tail, and keep the parked prefix.
func TestParkedPrefixIsTheNextTurn(t *testing.T) {
	env := newSlidingWindowEnv()
	kvc := env.kvc
	const promptLen = 20
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	key := "hermes:20260922_223259_a963cf0f"
	simulateKeyedRequest(t, kvc, key, prompt, []int32{900, 901, 902}, 4, 8, 12, 16, promptLen-1)
	_, off, ok := bestRestorableOffset(kvc.activePath, promptLen)
	if !ok || off != promptLen-1 {
		t.Fatalf("park offset=%d ok=%v", off, ok)
	}
	if !kvc.rewindCachesKeepingLive(kvc.activePath, off) {
		t.Fatal("rewind")
	}
	next := append(append([]int32{}, prompt...), 42, 43)
	session := kvc.begin(parkSlidingModel{}, next, key, false)
	if session == nil || !session.fastPath || session.cachedPrefix != off || len(session.remaining) != len(next)-off {
		t.Fatalf("cached=%d tail=%d fast=%v", session.cachedPrefix, len(session.remaining), session != nil && session.fastPath)
	}

	// The park file records that shorter prefix. A reloaded process resumes
	// from it the same way.
	kvc.lastSessionInputs = append([]int32(nil), prompt[:off]...)
	reloaded := append(append([]int32{}, prompt...), 7)
	again := kvc.begin(parkSlidingModel{}, reloaded, key, false)
	if again == nil || !again.fastPath || again.cachedPrefix != off || len(again.remaining) != len(reloaded)-off {
		t.Fatalf("reload cached=%d tail=%d fast=%v", again.cachedPrefix, len(again.remaining), again != nil && again.fastPath)
	}
}

// close() appends generated tokens past the prompt. The prompt-end snapshot
// has to still be the park point, and rewinding to it must not free the cache.
func TestCloseKeepsPromptSnapshotForPark(t *testing.T) {
	env := newSlidingWindowEnv()
	kvc := env.kvc
	const promptLen = 20
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	generated := []int32{900, 901, 902, 903, 904}
	simulateKeyedRequest(t, kvc, "hermes:20260922_223259_a963cf0f", prompt, generated, 4, 8, 12, 16, promptLen-1)

	_, off, ok := bestRestorableOffset(kvc.activePath, promptLen)
	if !ok || off != promptLen-1 {
		t.Fatalf("park offset=%d ok=%v", off, ok)
	}
	if kvc.maxCacheOffset() != promptLen+len(generated) {
		t.Fatalf("live offset=%d", kvc.maxCacheOffset())
	}
	if !kvc.rewindCachesKeepingLive(kvc.activePath, off) {
		t.Fatal("rewind to the prompt snapshot failed")
	}
	if kvc.minCacheOffset() != off || kvc.maxCacheOffset() != off {
		t.Fatalf("after rewind min=%d max=%d", kvc.minCacheOffset(), kvc.maxCacheOffset())
	}
}

// A park restore installs one edge. Without a snapshot taken at that offset,
// the next reply cannot rewind the sliding window, and a failed rewind must
// leave the tokens that are already resident.
func TestPageOutRestoredEdgeRewindsAfterGenerate(t *testing.T) {
	env := newSlidingWindowEnv()
	kvc := env.kvc
	kvc.ensureRoot()
	const off = 12
	prompt := make([]int32, off)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	feedAll(kvc.caches, prompt)
	node := kvc.root.appendChild(kvc.key(prompt), off)
	node.user = true
	kvc.activePath = []*trieNode{kvc.root, node}
	kvc.pageOut(node)

	generated := []int32{7, 8, 9}
	feedAll(kvc.caches, generated)
	live := kvc.minCacheOffset()
	frontier := kvc.activePath[len(kvc.activePath)-1]
	stored := kvc.key(append(prompt, generated...))
	kvc.pageOut(kvc.advancePath(frontier, stored[frontier.endOffset:live], live))

	_, got, ok := bestRestorableOffset(kvc.activePath, off)
	if !ok || got != off {
		t.Fatalf("restored edge offset=%d ok=%v", got, ok)
	}
	if !kvc.rewindCachesKeepingLive(kvc.activePath, got) {
		t.Fatal("snapshot of the restored edge should rewind")
	}
	if kvc.minCacheOffset() != off || kvc.maxCacheOffset() != off {
		t.Fatalf("offset min=%d max=%d", kvc.minCacheOffset(), kvc.maxCacheOffset())
	}

	// Same shape, no snapshot: refuse, and do not free the resident tokens.
	bare := newSlidingWindowEnv()
	bare.kvc.ensureRoot()
	feedAll(bare.kvc.caches, prompt)
	leaf := bare.kvc.root.appendChild(bare.kvc.key(prompt), off)
	leaf.user = true
	bare.kvc.activePath = []*trieNode{bare.kvc.root, leaf}
	feedAll(bare.kvc.caches, generated)
	live = bare.kvc.minCacheOffset()
	frontier = bare.kvc.activePath[len(bare.kvc.activePath)-1]
	stored = bare.kvc.key(append(prompt, generated...))
	bare.kvc.pageOut(bare.kvc.advancePath(frontier, stored[frontier.endOffset:live], live))
	_, got, ok = bestRestorableOffset(bare.kvc.activePath, off)
	if ok && got == off && bare.kvc.rewindCachesKeepingLive(bare.kvc.activePath, got) {
		t.Fatal("snapshot-less edge rewound")
	}
	if bare.kvc.maxCacheOffset() != off+len(generated) {
		t.Fatalf("failed rewind moved cache to %d", bare.kvc.maxCacheOffset())
	}
}

// Gemma full-attention layers often have no trie snapshot of their own.
// They still hold the prefix, so park must drop that tail instead of
// refusing the rewind and leaving the next process to cold-prefill.
func TestDenseTailRewindsWithoutSnapshot(t *testing.T) {
	const matched, live = 4, 8
	tokens := make([]int32, live)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	sw := &fakeSlidingWindowCache{maxSize: matched, tracker: &snapshotTracker{}}
	sw.PrepareSnapshots([]int{matched})
	sw.feed(tokens)
	taken := sw.TakeSnapshots()
	if len(taken) == 0 || taken[0] == nil {
		t.Fatal("sliding snapshot missing")
	}
	data := make([]float32, live*64)
	for i := range data {
		data[i] = float32(i%5) * 0.01
	}
	k := mlx.FromValues(append([]float32{}, data...), 1, 1, live, 64).AsType(mlx.DTypeBFloat16)
	v := mlx.FromValues(append([]float32{}, data...), 1, 1, live, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k, v)
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer dense.Free()
	if !dense.InstallPark(k, v, live) {
		t.Fatal("install dense prefix")
	}

	c := &kvCache{caches: []cache.Cache{sw, dense}}
	c.ensureRoot()
	node := c.root.appendChild(c.key(tokens[:matched]), matched)
	node.snapshots = []cache.Snapshot{taken[0], nil}
	c.activePath = []*trieNode{c.root, node}
	if !c.rewindCachesKeepingLive(c.activePath, matched) {
		t.Fatal("dense layer without a snapshot aborted the park rewind")
	}
	if sw.Offset() != matched || dense.Offset() != matched {
		t.Fatalf("sliding=%d dense=%d", sw.Offset(), dense.Offset())
	}

	sw2 := &fakeSlidingWindowCache{maxSize: matched, tracker: &snapshotTracker{}}
	sw2.feed(tokens)
	k2 := mlx.FromValues(append([]float32{}, data...), 1, 1, live, 64).AsType(mlx.DTypeBFloat16)
	v2 := mlx.FromValues(append([]float32{}, data...), 1, 1, live, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k2, v2)
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer dense2.Free()
	if !dense2.InstallPark(k2, v2, live) {
		t.Fatal("install second dense prefix")
	}
	bare := &kvCache{caches: []cache.Cache{sw2, dense2}}
	bare.ensureRoot()
	leaf := bare.root.appendChild(bare.key(tokens[:matched]), matched)
	bare.activePath = []*trieNode{bare.root, leaf}
	if bare.rewindCachesKeepingLive(bare.activePath, matched) {
		t.Fatal("sliding layer without a snapshot rewound")
	}
	if sw2.Offset() != live || dense2.Offset() != live {
		t.Fatalf("refused rewind moved sliding=%d dense=%d", sw2.Offset(), dense2.Offset())
	}
}

func parkKVData(n int, base float32) []float32 {
	out := make([]float32, n*64)
	for i := range out {
		out[i] = base + float32(i%9)*0.01
	}
	return out
}

func parkFeedBoth(t *testing.T, rot *cache.RotatingKVCache, dense *cache.KVCache, n int, base float32) {
	t.Helper()
	k1 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	v1 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	k2 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	v2 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k1, v1, k2, v2)
	rot.Update(nil, k1, v1)
	dense.Update(nil, k2, v2)
}

// A prefill chunk is wider than the sliding window and park can run before
// the first decode token trims it. The file has to keep the trailing window,
// at the absolute offset, so the retry resumes instead of cold-prefilling.
func TestFatPrefillChunkParksTheWindow(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-fat-chunk"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	// Prefill stops on the last prompt token. The cache offset and the
	// prompt-end snapshot are the same, so park exports without rewinding.
	session.schedulePrefillSnapshots([]int{promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen-1, 1)
	if rot.Offset() != promptLen-1 || rot.RingWriteIndex() <= window {
		t.Fatalf("prefill offset=%d idx=%d window=%d", rot.Offset(), rot.RingWriteIndex(), window)
	}
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset < promptLen-1 {
		t.Fatalf("park %+v", parked)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.Offset() != parked.Offset || rot2.RingWriteIndex() != window {
		t.Fatalf("restored offset=%d idx=%d want offset %d window %d", rot2.Offset(), rot2.RingWriteIndex(), parked.Offset, window)
	}
	next := append(append([]int32{}, prompt...), 42)
	resumed := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if resumed == nil || !resumed.fastPath || resumed.cachedPrefix != parked.Offset {
		t.Fatalf("cached=%d fast=%v want %d", resumed.cachedPrefix, resumed != nil && resumed.fastPath, parked.Offset)
	}
}

// A client timeout between snapshot boundaries has already computed a
// prefix past the last snapshot. close() pages that frontier out, so the
// park file is the token the timeout reached. The retry resumes there.
func TestCancelMidPrefillParksLastSnapshot(t *testing.T) {
	runtime.LockOSThread()
	const window, chunk = 32, 64
	const promptLen = 400
	const snap = 128
	const fed = snap + chunk // 192, past the snapshot and short of the next one
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-mid-prefill"
	cleanupParkDirs(t, model)

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{snap})
	for done := 0; done < fed; {
		n := min(chunk, fed-done)
		parkFeedBoth(t, rot, dense, n, float32(done+1))
		done += n
	}
	if rot.Offset() != fed {
		t.Fatalf("prefill offset=%d want %d", rot.Offset(), fed)
	}
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != fed {
		t.Fatalf("park %+v want live prefix %d", parked, fed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.Offset() != fed || rot2.RingWriteIndex() != window {
		t.Fatalf("restored offset=%d idx=%d want %d window %d", rot2.Offset(), rot2.RingWriteIndex(), fed, window)
	}
	hit := r2.cache.begin(parkSlidingModel{}, prompt, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != fed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, fed)
	}
}

// Gemma's 65975-token prefill is many chunks of 2× the sliding window, and
// the last chunk is a short tail that ends on the final prompt token. The
// prompt-end snapshot has to survive those chunks so the park file is that
// prefix, and a later decode has to rewind onto it instead of dropping it.
func TestChunkedPrefillParksPromptEnd(t *testing.T) {
	runtime.LockOSThread()
	const window, chunk = 32, 64
	const promptLen = 1 + chunk*5 + 20 // 341; body is 340, last chunk is short
	const processed = promptLen - 1
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-chunked-prefill"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{256, processed})
	for done := 0; done < processed; {
		n := min(chunk, processed-done)
		parkFeedBoth(t, rot, dense, n, float32(done+1))
		done += n
	}
	if rot.Offset() != processed || dense.Offset() != processed {
		t.Fatalf("prefill rotating=%d dense=%d want %d", rot.Offset(), dense.Offset(), processed)
	}
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want offset %d", parked, processed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.RingWriteIndex() != window || rot2.Offset() != processed {
		t.Fatalf("restored offset=%d idx=%d want %d and window %d", rot2.Offset(), rot2.RingWriteIndex(), processed, window)
	}
	next := append(append([]int32{}, prompt...), 42, 43, 44, 45)
	resumed := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if resumed == nil || !resumed.fastPath || resumed.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", resumed.cachedPrefix, resumed != nil && resumed.fastPath, processed)
	}
	// The retry prefills the token prefill withheld, then decodes.
	parkFeedBoth(t, rot2, dense2, 1, 9)
	for i := 0; i < 4; i++ {
		parkFeedBoth(t, rot2, dense2, 1, float32(20+i))
	}
	resumed.close()
	again, err := r2.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	// Five new tokens are inside the rewrite gap. The parked prompt end
	// stays, and this turn's live cache is left where the decode stopped.
	if again.Parked || again.Reason != "already parked" || rot2.Offset() != len(next) {
		t.Fatalf("decode park %+v live=%d", again, rot2.Offset())
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != processed {
		t.Fatalf("file offset=%d want %d err=%v", metaOffset(meta), processed, err)
	}
	rot3 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense3 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot3.Free()
	defer dense3.Free()
	r3 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r3.cache.caches = []cache.Cache{rot3, dense3}
	if err := r3.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	further := append(append([]int32{}, next...), 99)
	hit := r3.cache.begin(parkSlidingModel{}, further, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// A finished turn decodes before it parks. The prompt-end snapshot is still
// lazy in the fat prefill buffer when the first decode token trims that
// buffer and then wraps the ring. The park has to rewind onto that snapshot
// or the next load cold-prefills the prompt.
func TestDecodeThenParkRewindsToPromptEnd(t *testing.T) {
	runtime.LockOSThread()
	const window, chunk = 32, 64
	const promptLen = 1 + chunk*3 + 20
	const processed = promptLen - 1
	const genN = window + 8
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-decode-then-park"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{processed})
	for done := 0; done < processed; {
		n := min(chunk, processed-done)
		parkFeedBoth(t, rot, dense, n, float32(done+1))
		done += n
	}
	generated := make([]int32, genN)
	for i := range generated {
		generated[i] = int32(1000 + i)
		parkFeedBoth(t, rot, dense, 1, float32(50+i))
	}
	session.outputs = generated
	if rot.Offset() != processed+genN {
		t.Fatalf("after decode offset=%d want %d", rot.Offset(), processed+genN)
	}
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want prompt end %d", parked, processed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.Offset() != processed || rot2.RingWriteIndex() != window {
		t.Fatalf("restored offset=%d idx=%d want %d window %d", rot2.Offset(), rot2.RingWriteIndex(), processed, window)
	}
	next := append(append([]int32{}, prompt...), generated...)
	next = append(next, 7)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// gemma4 26b-optiq parks 8×256 sliding windows and 2×512 full-attention
// prefixes. Dense bf16 of that prefix does not fit this volume, so the
// writer keeps 4-bit. The next turn has to fast-path from that file.
func TestOptiqShapeFourBitResumes(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const processed = promptLen - 1
	const slideHeads, slideDim = 8, 256
	const fullHeads, fullDim = 2, 512
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-optiq-shape"
	t.Cleanup(func() {
		parkBudgetLimit = 0
		parkAlwaysQuantize = false
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rotElems := int64(2 * slideHeads * window * slideDim)
	denseElems := int64(2 * fullHeads * processed * fullDim)
	denseBytes := (rotElems + denseElems) * 2
	four := affineQuantBytes(rotElems+denseElems, 4)
	if four >= denseBytes {
		t.Fatalf("4-bit %d is not under dense %d", four, denseBytes)
	}
	parkAlwaysQuantize = false
	parkBudgetLimit = denseBytes - 1

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{processed})
	k1, v1 := gemmaHeadPair(t, slideHeads, processed, slideDim, 0.03)
	k2, v2 := gemmaHeadPair(t, fullHeads, processed, fullDim, 0.05)
	rot.Update(nil, k1, v1)
	dense.Update(nil, k2, v2)
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want %d", parked, processed)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || len(meta.Layers) != 2 || meta.Layers[0].Bits != 4 || meta.Layers[1].Bits != 4 {
		t.Fatalf("meta bits=%v err=%v", metaBits(meta), err)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.Offset() != processed || rot2.RingWriteIndex() != window || dense2.Offset() != processed {
		t.Fatalf("restored rot off=%d idx=%d dense=%d", rot2.Offset(), rot2.RingWriteIndex(), dense2.Offset())
	}
	next := append(append([]int32{}, prompt...), 7)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// A prefill can finish with the KV on the prompt and no trie snapshot yet
// (the leaf sits past the prompt, or the path is only the root). That
// prefix still has to be the file the next load resumes, or the retry
// cold-prefills the whole session.
func TestLivePrefixParksWithoutTrieSnapshot(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const processed = promptLen - 1
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-live-no-snapshot"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.ensureRoot()
	parkFeedBoth(t, rot, dense, processed, 0.2)
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want offset %d", parked, processed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 9)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}

	// Generated tokens sit past the prompt and the ring has no snapshot.
	// Exporting that offset would name tokens the prompt does not contain.
	past := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	pastDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer past.Free()
	defer pastDense.Free()
	pastR := &Runner{Model: parkSlidingModel{}, modelName: model + "-past"}
	t.Cleanup(func() { os.RemoveAll(mlxKVParkDir(model + "-past")) })
	pastR.cache.caches = []cache.Cache{past, pastDense}
	pastR.cache.ensureRoot()
	parkFeedBoth(t, past, pastDense, promptLen+8, 0.4)
	pastR.cache.lastSessionInputs = append([]int32(nil), prompt...)
	pastR.cache.lastPromptCacheKey = key
	skipped, err := pastR.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if skipped.Parked || skipped.Reason != "no restorable offset" {
		t.Fatalf("past-prompt park %+v", skipped)
	}
}

// The trie can name an earlier boundary that has no rotating snapshot.
// Rewind then fails. The live cache is still the prompt prefix and has to
// be the file, or the next load cold-prefills it.
func TestRewindMissParksTheLivePrefix(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const processed = promptLen - 1
	const earlier = 40
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-rewind-miss"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.ensureRoot()
	leaf := r.cache.root.appendChild(r.cache.key(prompt[:earlier]), earlier)
	r.cache.activePath = []*trieNode{r.cache.root, leaf}
	parkFeedBoth(t, rot, dense, processed, 0.3)
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want live prefix %d", parked, processed)
	}
	if rot.Offset() != processed || dense.Offset() != processed {
		t.Fatalf("rewind moved rot=%d dense=%d", rot.Offset(), dense.Offset())
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 11)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// The cancelled 09:06 prefill had already passed an earlier snapshot.
// Parking that snapshot rewound the live window, and the retry prefilled
// the tokens the forward had finished. Those tokens are a prefix of the
// same prompt, so the file has to start at the live offset.
func TestEarlierSnapshotDoesNotRewindTheLivePrefix(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const earlier = 40
	const processed = promptLen - 1
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-keep-live-past-snapshot"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.ensureRoot()
	parkFeedBoth(t, rot, dense, earlier, 0.3)
	leaf := r.cache.root.appendChild(r.cache.key(prompt[:earlier]), earlier)
	r.cache.activePath = []*trieNode{r.cache.root, leaf}
	r.cache.pageOut(leaf)
	if !leaf.hasSnapshots() {
		t.Fatal("earlier boundary has no snapshot")
	}
	parkFeedBoth(t, rot, dense, processed-earlier, 0.6)
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want live prefix %d", parked, processed)
	}
	if rot.Offset() != processed || dense.Offset() != processed {
		t.Fatalf("rewind moved rot=%d dense=%d want %d", rot.Offset(), dense.Offset(), processed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 11)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// A prefill that is killed before Done still has to leave a file. The
// checkpoint writes the live prefix and does not rewind, so the next chunk
// keeps going. A kill then resumes from that prefix instead of token 0.
func TestPrefillCheckpointResumesWithoutRewind(t *testing.T) {
	runtime.LockOSThread()
	prevGap := mlxKVParkCheckpointGap
	mlxKVParkCheckpointGap = 16
	const window = 32
	const promptLen = 100
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-checkpoint"
	t.Cleanup(func() {
		mlxKVParkCheckpointGap = prevGap
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	parkFeedBoth(t, rot, dense, 40, 0.4)
	r.checkpointLiveKV()
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != 40 {
		t.Fatalf("first checkpoint %+v err=%v", meta, err)
	}
	if rot.Offset() != 40 || dense.Offset() != 40 || len(r.cache.lastSessionInputs) != promptLen {
		t.Fatalf("checkpoint moved rot=%d dense=%d inputs=%d", rot.Offset(), dense.Offset(), len(r.cache.lastSessionInputs))
	}
	parkFeedBoth(t, rot, dense, 8, 0.5)
	r.checkpointLiveKV()
	meta, err = readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != 40 {
		t.Fatalf("gap checkpoint %+v err=%v", meta, err)
	}
	if rot.Offset() != 48 {
		t.Fatalf("small growth rewound rot to %d", rot.Offset())
	}
	parkFeedBoth(t, rot, dense, 16, 0.6)
	r.checkpointLiveKV()
	if rot.Offset() != 64 || dense.Offset() != 64 || len(r.cache.lastSessionInputs) != promptLen {
		t.Fatalf("second checkpoint moved rot=%d dense=%d inputs=%d", rot.Offset(), dense.Offset(), len(r.cache.lastSessionInputs))
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 11)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != 64 {
		t.Fatalf("cached=%d fast=%v want 64", hit.cachedPrefix, hit != nil && hit.fastPath)
	}
}

// A quantize panic used to escape the prefill. The pipeline defers then skip
// the exit park, and the retry cold-prefills. The checkpoint has to swallow
// that and leave the live cache where the next chunk expects it.
func TestCheckpointPanicLeavesTheCache(t *testing.T) {
	runtime.LockOSThread()
	prevGap := mlxKVParkCheckpointGap
	prevHook := parkPersistHook
	mlxKVParkCheckpointGap = 8
	parkPersistHook = func(int) error { panic("quantize failed") }
	const window = 32
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-checkpoint-panic"
	t.Cleanup(func() {
		mlxKVParkCheckpointGap = prevGap
		parkPersistHook = prevHook
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, 40)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	parkFeedBoth(t, rot, dense, 20, 0.7)
	r.checkpointLiveKV()
	if rot.Offset() != 20 || dense.Offset() != 20 {
		t.Fatalf("panic moved rot=%d dense=%d", rot.Offset(), dense.Offset())
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta != nil {
		t.Fatalf("panic published %+v err=%v", meta, err)
	}
}

// The generation stub is the tail of the prompt. The next turn replaces it,
// so a file that includes those tokens sits past the match and the restored
// sliding window is freed. The park has to stop on the prefix the next turn
// still starts with.
func TestParkStopsBeforeGenStub(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 100
	const stable = 90
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-gen-stub"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.lastPromptCacheKey = key
	r.cache.promptStableLen = stable
	parkFeedBoth(t, rot, dense, 80, 0.4)
	r.checkpointLiveKV()
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != 80 {
		t.Fatalf("checkpoint %+v err=%v", meta, err)
	}
	if len(r.cache.lastSessionInputs) != promptLen {
		t.Fatalf("checkpoint shortened inputs to %d", len(r.cache.lastSessionInputs))
	}
	parkFeedBoth(t, rot, dense, promptLen-1-80, 0.5)
	if rot.Offset() != promptLen-1 || dense.Offset() != promptLen-1 {
		t.Fatalf("prefill rot=%d dense=%d", rot.Offset(), dense.Offset())
	}
	r.checkpointLiveKV()
	res, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if res.Parked && res.Offset > stable {
		t.Fatalf("park published the stub at %d", res.Offset)
	}
	meta, err = readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != 80 || meta.Offset > stable {
		t.Fatalf("file %+v err=%v", meta, err)
	}
	if rot.Offset() != promptLen-1 {
		t.Fatalf("park rewound a live prefill to %d", rot.Offset())
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	// Same history, stub replaced. Tokens past `stable` are not the old tail.
	next := append(append([]int32{}, prompt[:stable]...), 9001, 9002)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != 80 {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want 80", cached, fast)
	}
}

// The generation stub is the tail of the prompt. A snapshot on that prefix
// has to win over the prompt-end snapshot, which the next turn does not replay.
func TestParkUsesStableSnapshot(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 100
	const stable = 90
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-stable-snap"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	r.cache.promptStableLen = stable
	session.schedulePrefillSnapshots(withStablePrefixSnapshot([]int{64, promptLen - 1}, stable, promptLen))
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.parkBeforeDone(session)
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != stable {
		t.Fatalf("park offset=%v err=%v", metaOffset(meta), err)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt[:stable]...), 9001, 9002)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != stable {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want %d", cached, fast, stable)
	}
}

// A file written before the stable cap includes the generation stub. The
// next turn does not replay that tail. Keeping the longer file makes the
// reload free the sliding window and cold-prefill the session.
func TestStubInclusiveParkIsReplaced(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 100
	const stable = 90
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-stub-tail"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 0
	r.parkBeforeDone(session)
	stub, err := readKVParkMeta(model)
	if err != nil || stub == nil || stub.Offset <= stable {
		t.Fatalf("stub file offset=%v err=%v", metaOffset(stub), err)
	}

	r.cache.promptStableLen = stable
	res, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !res.Parked || res.Offset <= 0 || res.Offset > stable {
		t.Fatalf("stub tail kept %+v", res)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != res.Offset || meta.Offset > stable {
		t.Fatalf("file %+v err=%v", meta, err)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt[:stable]...), 9001, 9002)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != res.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want %d", cached, fast, res.Offset)
	}
}

// A budget that cannot hold 4-bit still has to write a narrower file. A
// wrapped sliding window (head 256) plus a longer full-attention prefix
// (head 512) has to resume from that file. optiq itself fits at 4-bit;
// that path is TestOptiqShapeFourBitResumes.
func TestNarrowWrappedGemmaResumes(t *testing.T) {
	runtime.LockOSThread()
	const window, chunk = 32, 64
	const promptLen = 1 + chunk*3 + 20
	const processed = promptLen - 1
	const genN = window + 8
	const heads, slide, full = 8, 256, 512
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-narrow-wrapped"
	t.Cleanup(func() {
		parkBudgetLimit = 0
		parkAlwaysQuantize = false
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	parkAlwaysQuantize = false
	rotElems := int64(2 * heads * window * slide)
	denseElems := int64(2 * heads * processed * full)
	three := affineQuantBytes(rotElems+denseElems, 3)
	four := affineQuantBytes(rotElems+denseElems, 4)
	if three >= four {
		t.Fatalf("3-bit %d is not under 4-bit %d", three, four)
	}
	parkBudgetLimit = three

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{processed})
	for done := 0; done < processed; {
		n := min(chunk, processed-done)
		parkFeedShapes(t, rot, dense, n, heads, slide, full, float32(done+1))
		done += n
	}
	generated := make([]int32, genN)
	for i := range generated {
		generated[i] = int32(1000 + i)
		parkFeedShapes(t, rot, dense, 1, heads, slide, full, float32(50+i))
	}
	session.outputs = generated
	session.close()

	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want prompt end %d", parked, processed)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || len(meta.Layers) != 2 {
		t.Fatalf("meta: %v %+v", err, meta)
	}
	if meta.Layers[0].Bits != 3 || meta.Layers[1].Bits != 3 {
		t.Fatalf("park bits rotating=%d dense=%d, want 3 (budget %d)", meta.Layers[0].Bits, meta.Layers[1].Bits, parkBudgetLimit)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if rot2.Offset() != processed || rot2.RingWriteIndex() != window || dense2.Offset() != processed {
		t.Fatalf("restored rotating=%d idx=%d dense=%d want offset %d window %d", rot2.Offset(), rot2.RingWriteIndex(), dense2.Offset(), processed, window)
	}
	next := append(append([]int32{}, prompt...), generated...)
	next = append(next, 7)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

// The turn after a restore generates a tail. The following turn has to rewind
// onto the prompt snapshot. Freeing the restored window there cold-prefills
// the whole session.
func TestResumedTurnRewindsWithoutColdPrefill(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const processed = promptLen - 1
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-second-turn"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{processed})
	parkFeedBoth(t, rot, dense, processed, 1)
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want %d", parked, processed)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 42, 43, 44, 45)
	turn := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if turn == nil || !turn.fastPath || turn.cachedPrefix != processed {
		t.Fatalf("resume cached=%d fast=%v want %d", turn.cachedPrefix, turn != nil && turn.fastPath, processed)
	}
	promptEnd := len(next) - 1
	turn.schedulePrefillSnapshots([]int{promptEnd})
	parkFeedBoth(t, rot2, dense2, len(next)-turn.cachedPrefix, 2)
	const genN = 10
	generated := make([]int32, genN)
	for i := range generated {
		generated[i] = int32(800 + i)
		parkFeedBoth(t, rot2, dense2, 1, float32(9+i))
	}
	turn.outputs = generated
	turn.close()
	if rot2.Offset() != len(next)+genN {
		t.Fatalf("after resumed turn offset=%d want %d", rot2.Offset(), len(next)+genN)
	}

	third := append(append([]int32{}, next...), generated...)
	third = append(third, 7)
	again := r2.cache.begin(parkSlidingModel{}, third, key, false)
	if again == nil || again.cachedPrefix < promptEnd {
		cached := -1
		fast := false
		if again != nil {
			cached = again.cachedPrefix
			fast = again.fastPath
		}
		t.Fatalf("following turn cold-prefilled: cached=%d fast=%v want at least %d", cached, fast, promptEnd)
	}
}

// A 3-bit gemma file can still fail the write when the volume is tighter
// than statfs reported. The next narrower file has to be what the next
// load restores, or that load cold-prefills.
func TestDiskFullFallsThroughToNarrowerPark(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const promptLen = 80
	const processed = promptLen - 1
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-disk-full"
	t.Cleanup(func() {
		parkBudgetLimit = 0
		parkPersistHook = nil
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})
	rotElems := int64(2 * 1 * window * 64)
	denseElems := int64(2 * 1 * processed * 64)
	three := affineQuantBytes(rotElems+denseElems, 3)
	four := affineQuantBytes(rotElems+denseElems, 4)
	if three >= four {
		t.Fatalf("3-bit %d is not under 4-bit %d", three, four)
	}
	parkBudgetLimit = three
	sawWide := false
	parkPersistHook = func(bits int) error {
		if bits >= 3 {
			sawWide = true
			return syscall.ENOSPC
		}
		return nil
	}

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{processed})
	parkFeedBoth(t, rot, dense, processed, 1)
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !sawWide {
		t.Fatal("writer did not attempt a width the disk then rejected")
	}
	if !parked.Parked || parked.Offset != processed {
		t.Fatalf("park %+v want %d", parked, processed)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || len(meta.Layers) != 2 || meta.Layers[0].Bits != 2 || meta.Layers[1].Bits != 2 {
		t.Fatalf("meta bits=%v err=%v", metaBits(meta), err)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 7)
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != processed {
		t.Fatalf("cached=%d fast=%v want %d", hit.cachedPrefix, hit != nil && hit.fastPath, processed)
	}
}

func parkFeedShapes(t *testing.T, rot *cache.RotatingKVCache, dense *cache.KVCache, n, heads, slide, full int, base float32) {
	t.Helper()
	k1, v1 := gemmaHeadPair(t, heads, n, slide, base)
	k2, v2 := gemmaHeadPair(t, heads, n, full, base+0.1)
	rot.Update(nil, k1, v1)
	dense.Update(nil, k2, v2)
}

// A wrapped sliding window plus a longer full-attention prefix is the gemma4
// shape. Parking that prefix and loading it in a new process must resume the
// next turn from the parked offset instead of cold-prefilling the prompt.
func TestWrappedWindowParkResumes(t *testing.T) {
	const window, promptLen, genN = 32, 80, 6
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-wrapped-window"
	t.Cleanup(func() {
		parkAlwaysQuantize = false
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})
	// Force the 4-bit file. A dense round-trip would miss a dequantized
	// window whose absolute offset is past the ring. The width the disk
	// actually keeps is TestNarrowWrappedGemmaResumes.
	parkAlwaysQuantize = true

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	session.attachPrefillSnapshots()
	generated := []int32{900, 901, 902, 903, 904, 905}
	session.outputs = generated
	parkFeedBoth(t, rot, dense, genN, 3)
	session.close()
	if rot.Offset() <= window || dense.Offset() != promptLen+genN {
		t.Fatalf("live rotating=%d dense=%d", rot.Offset(), dense.Offset())
	}

	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked || parked.Offset < promptLen-window {
		t.Fatalf("park %+v", parked)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || len(meta.Layers) != 2 {
		t.Fatalf("meta: %v %+v", err, meta)
	}
	if meta.Layers[0].Bits != mlxKVParkQuantBits || meta.Layers[1].Bits != mlxKVParkQuantBits {
		t.Fatalf("park bits rotating=%d dense=%d", meta.Layers[0].Bits, meta.Layers[1].Bits)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if r2.cache.minCacheOffset() != parked.Offset || r2.cache.maxCacheOffset() != parked.Offset {
		t.Fatalf("restored min=%d max=%d want %d", r2.cache.minCacheOffset(), r2.cache.maxCacheOffset(), parked.Offset)
	}
	if rot2.RingWriteIndex() != window {
		t.Fatalf("ring idx=%d want %d", rot2.RingWriteIndex(), window)
	}

	next := append(append([]int32{}, prompt...), 42, 43)
	again := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if again == nil || !again.fastPath || again.cachedPrefix != parked.Offset {
		t.Fatalf("cached=%d fast=%v want %d", again.cachedPrefix, again != nil && again.fastPath, parked.Offset)
	}
	if len(again.remaining) != len(next)-parked.Offset {
		t.Fatalf("tail=%d want %d", len(again.remaining), len(next)-parked.Offset)
	}
}

// A client timeout during chunked prefill never reaches the Done park.
// The prefix the chunks already wrote has to be the next turn's cache hit.
func TestCancelledChunkedPrefillParks(t *testing.T) {
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-cancel-prefix"
	t.Cleanup(func() {
		parkAlwaysQuantize = false
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})
	parkAlwaysQuantize = true

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, 48, 1)
	parkFeedBoth(t, rot, dense, 32, 2)
	if rot.Offset() != promptLen || dense.Offset() != promptLen {
		t.Fatalf("prefill rotating=%d dense=%d", rot.Offset(), dense.Offset())
	}

	// Cancel: close attaches the chunk snapshots, then park writes them.
	// No Done message was sent.
	r.parkBeforeDone(session)
	live := r.cache.minCacheOffset()
	if live < 64 {
		t.Fatalf("cancelled prefill parked nothing useful, offset=%d", live)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != live || meta.Layers[0].Bits != mlxKVParkQuantBits {
		t.Fatalf("meta offset=%v bits=%v err=%v", metaOffset(meta), metaBits(meta), err)
	}

	again, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if again.Parked || again.Reason != "already parked" || r.cache.minCacheOffset() != live {
		t.Fatalf("second park %+v offset=%d", again, r.cache.minCacheOffset())
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	if err := r2.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 42)
	resumed := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if resumed == nil || !resumed.fastPath || resumed.cachedPrefix != live {
		t.Fatalf("cached=%d fast=%v want %d", resumed.cachedPrefix, resumed != nil && resumed.fastPath, live)
	}
}

// One park file per model. A timeout partway through the same prompt, or a
// shorter chat, must leave the finished session on disk.
func TestShorterTurnDoesNotReplaceLongerPark(t *testing.T) {
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-keep-longer"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset < 64 {
		t.Fatalf("kept offset=%v err=%v", metaOffset(kept), err)
	}

	shortRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	shortDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer shortRot.Free()
	defer shortDense.Free()
	short := &Runner{Model: parkSlidingModel{}, modelName: model}
	short.cache.caches = []cache.Cache{shortRot, shortDense}
	partial := short.cache.begin(parkSlidingModel{}, prompt, key, false)
	partial.schedulePrefillSnapshots([]int{32})
	parkFeedBoth(t, shortRot, shortDense, 48, 3)
	partial.close()
	skipped, err := short.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if skipped.Parked || skipped.Reason != "longer prefix parked" {
		t.Fatalf("partial prefill park %+v", skipped)
	}
	after, err := readKVParkMeta(model)
	if err != nil || after == nil || after.Offset != kept.Offset || after.PromptCacheKey != key {
		t.Fatalf("partial prefill replaced park offset=%v key=%v", metaOffset(after), afterKey(after))
	}
	if short.cache.minCacheOffset() != 48 {
		t.Fatalf("skip rewound the live prefix to %d", short.cache.minCacheOffset())
	}

	otherRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	otherDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer otherRot.Free()
	defer otherDense.Free()
	otherPrompt := make([]int32, 40)
	for i := range otherPrompt {
		otherPrompt[i] = int32(1000 + i)
	}
	other := &Runner{Model: parkSlidingModel{}, modelName: model}
	other.cache.caches = []cache.Cache{otherRot, otherDense}
	otherSession := other.cache.begin(parkSlidingModel{}, otherPrompt, "other-session", false)
	otherSession.schedulePrefillSnapshots([]int{32})
	parkFeedBoth(t, otherRot, otherDense, 40, 5)
	other.parkBeforeDone(otherSession)
	still, err := readKVParkMeta(model)
	if err != nil || still == nil || still.Offset != kept.Offset || still.PromptCacheKey != key {
		t.Fatalf("shorter session replaced park offset=%v key=%v", metaOffset(still), afterKey(still))
	}

	diverged := append([]int32{}, prompt...)
	diverged[0] = 9
	divRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	divDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer divRot.Free()
	defer divDense.Free()
	div := &Runner{Model: parkSlidingModel{}, modelName: model}
	div.cache.caches = []cache.Cache{divRot, divDense}
	divSession := div.cache.begin(parkSlidingModel{}, diverged, key, false)
	divSession.schedulePrefillSnapshots([]int{32})
	parkFeedBoth(t, divRot, divDense, 48, 7)
	divSession.close()
	replaced, err := div.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !replaced.Parked || replaced.Offset >= kept.Offset {
		t.Fatalf("diverged park %+v", replaced)
	}
	now, err := readKVParkMeta(model)
	if err != nil || now == nil || now.Offset >= kept.Offset || len(now.Tokens) == 0 || now.Tokens[0] != 9 {
		t.Fatalf("diverged prompt left offset=%v token0=%v", metaOffset(now), firstParkToken(now))
	}
}

// The fulfillment gate used to publish the Hermes window as
// fulfill:complete:anon. The tokens are the chat. The next load has to
// resume them under hermes:20260922_223259_a963cf0f instead of prefilling
// the whole prompt, and the file has to take that name so the turn after
// the reload is the same session.
func TestForeignKeyParkResumesHermesPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const foreign = "fulfill:complete:anon"
	const model = "park-e2e-foreign-key"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset <= 0 {
		t.Fatalf("park offset=%v err=%v", metaOffset(kept), err)
	}
	if err := rewriteParkCacheKey(model, foreign); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt...), 9001, 9002)

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("reinstall cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
	tagged, err := readKVParkMeta(model)
	if err != nil || tagged == nil || tagged.PromptCacheKey != key || tagged.Offset != kept.Offset {
		t.Fatalf("file after claim key=%v offset=%v", afterKey(tagged), metaOffset(tagged))
	}

	if err := rewriteParkCacheKey(model, foreign); err != nil {
		t.Fatal(err)
	}
	rot3 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense3 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot3.Free()
	defer dense3.Free()
	r3 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r3.cache.caches = []cache.Cache{rot3, dense3}
	if err := r3.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if r3.cache.lastPromptCacheKey != foreign {
		t.Fatalf("load left key %q", r3.cache.lastPromptCacheKey)
	}
	r3.cache.reinstallPark = r3.reinstallKVPark
	loaded := r3.cache.begin(parkSlidingModel{}, next, key, false)
	if loaded == nil || !loaded.fastPath || loaded.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if loaded != nil {
			cached, fast = loaded.cachedPrefix, loaded.fastPath
		}
		t.Fatalf("load cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

// The reload builds one trie edge that ends at the parked offset. The next
// turn diverges a few hundred tokens before that edge. A sliding window
// cannot restore the middle, so the chat used to prefill the whole session.
// The checkpoint this file replaced is still a prefix of that turn.
func TestEarlierParkResumesWhenTailDiverges(t *testing.T) {
	runtime.LockOSThread()
	const window = 32
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-earlier-prefix"
	dir := mlxKVParkDir(model)
	t.Cleanup(func() {
		os.RemoveAll(dir)
		os.RemoveAll(mlxKVParkTmpDir(dir))
		os.RemoveAll(mlxKVParkBackupDir(dir))
		os.RemoveAll(mlxKVParkPrevDir(dir))
	})

	prompt := make([]int32, 80)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	parkFeedBoth(t, rot, dense, 40, 1)
	if _, err := r.writeParkAt(&r.cache, 40, 0, false); err != nil {
		t.Fatal(err)
	}
	first, err := readKVParkMeta(model)
	if err != nil || first == nil || first.Offset != 40 {
		t.Fatalf("first park offset=%v err=%v", metaOffset(first), err)
	}
	parkFeedBoth(t, rot, dense, 24, 2)
	if rot.Offset() != 64 {
		t.Fatalf("live offset %d", rot.Offset())
	}
	if _, err := r.writeParkAt(&r.cache, 64, 0, false); err != nil {
		t.Fatal(err)
	}
	current, err := readKVParkMeta(model)
	if err != nil || current == nil || current.Offset != 64 {
		t.Fatalf("current park offset=%v err=%v", metaOffset(current), err)
	}
	prev, err := readParkMetaFile(filepath.Join(mlxKVParkPrevDir(dir), "park.json"))
	if err != nil || prev == nil || prev.Offset != 40 {
		t.Fatalf("earlier park offset=%v err=%v", metaOffset(prev), err)
	}

	diverged := append(append([]int32{}, prompt[:50]...), 9001, 9002)
	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	hit := r2.cache.begin(parkSlidingModel{}, diverged, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != 40 {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("empty cached=%d fast=%v want 40", cached, fast)
	}

	// Load publishes the longer file before the chat runs. The divergent
	// turn still has to leave that window and resume the earlier prefix.
	rot3 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense3 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot3.Free()
	defer dense3.Free()
	r3 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r3.cache.caches = []cache.Cache{rot3, dense3}
	if err := r3.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	if r3.cache.minCacheOffset() != 64 {
		t.Fatalf("load offset %d", r3.cache.minCacheOffset())
	}
	r3.cache.reinstallPark = r3.reinstallKVPark
	hit = r3.cache.begin(parkSlidingModel{}, diverged, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != 40 {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("loaded cached=%d fast=%v want 40", cached, fast)
	}
}

// A bg:digest turn on the same runner frees the live Hermes window. The
// next Hermes prompt used to match nothing and prefill every token. The
// park file is the copy that turn has to load.
func TestDigestTurnReloadsHermesPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const digestKey = "bg:digest:6270b44764f80089"
	const model = "park-e2e-digest-between"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.reinstallPark = r.reinstallKVPark
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset <= 0 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}

	resident := rot.Offset()
	if resident <= 0 {
		t.Fatalf("resident offset %d", resident)
	}
	digest := make([]int32, 8)
	for i := range digest {
		digest[i] = int32(8000 + i)
	}
	other := r.cache.begin(parkSlidingModel{}, digest, digestKey, false)
	if other == nil || other.aside == nil || other.cachedPrefix != 0 || other.caches[0] == cache.Cache(rot) {
		t.Fatal("digest prefilled on the hermes caches")
	}
	// The pipeline names this request before prefill. A checkpoint of the
	// probe must not replace the Hermes file, and close has to put the
	// chat key back or the unload park publishes that window under the digest.
	probe, ok := other.caches[0].(*cache.KVCache)
	if !ok {
		t.Fatalf("probe cache %T", other.caches[0])
	}
	n := kept.Offset + 16
	k := mlx.FromValues(parkKVData(n, 3), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	v := mlx.FromValues(parkKVData(n, 3.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k, v)
	probe.Update(nil, k, v)
	if probe.Offset() <= kept.Offset {
		t.Fatalf("probe offset %d did not pass the hermes file %d", probe.Offset(), kept.Offset)
	}
	longer := make([]int32, n)
	for i := range longer {
		longer[i] = int32(8000 + i)
	}
	r.cache.lastPromptCacheKey = digestKey
	r.cache.lastSessionInputs = longer
	r.cache.promptStableLen = 0
	r.cache.unkeyedRequest = false
	r.checkpointLiveKV()
	mid, err := readKVParkMeta(model)
	if err != nil || mid == nil || mid.Offset != kept.Offset || mid.PromptCacheKey != key {
		t.Fatalf("digest checkpoint replaced park offset=%v key=%v", metaOffset(mid), afterKey(mid))
	}
	r.parkBeforeDone(other)
	if rot.Offset() != resident {
		t.Fatalf("digest moved the hermes window to %d", rot.Offset())
	}
	if r.cache.lastPromptCacheKey != key {
		t.Fatalf("close left key %q", r.cache.lastPromptCacheKey)
	}
	still, err := readKVParkMeta(model)
	if err != nil || still == nil || still.Offset != kept.Offset || still.PromptCacheKey != key {
		t.Fatalf("digest replaced park offset=%v key=%v", metaOffset(still), afterKey(still))
	}

	// The next chat does not append the generation stub. It ends the previous
	// turn and continues from the stable prefix. A window left on the stub
	// cannot rewind, and that turn prefills the whole prompt.
	if kept.Offset <= 0 || kept.Offset >= promptLen {
		t.Fatalf("park offset %d did not stop before the stub", kept.Offset)
	}
	continued := append(append([]int32{}, prompt[:kept.Offset]...), 7001, 7002)
	hit := r.cache.begin(parkSlidingModel{}, continued, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("after digest cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

// The digest ran in this process and left its own window resident.
// The Hermes prefix is only on disk. The next chat has to load that
// file. Asiding the digest and prefilling on empty caches is the
// 65975-token miss.
func TestHermesReloadsParkOverResidentDigest(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const digestKey = "bg:digest:6270b44764f80089"
	const model = "park-e2e-hermes-over-digest"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.reinstallPark = r.reinstallKVPark
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset <= 0 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}

	// The digest replaced the resident window. The file is still the chat.
	dRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer dRot.Free()
	defer dDense.Free()
	const digestN = 12
	parkFeedBoth(t, dRot, dDense, digestN, 4)
	digest := make([]int32, digestN)
	for i := range digest {
		digest[i] = int32(8000 + i)
	}
	r.cache.caches = []cache.Cache{dRot, dDense}
	r.cache.root = nil
	r.cache.activePath = nil
	r.cache.ensureRoot()
	leaf := r.cache.root.appendChild(r.cache.key(digest), digestN)
	r.cache.activePath = []*trieNode{r.cache.root, leaf}
	r.cache.lastPromptCacheKey = digestKey
	r.cache.lastSessionInputs = append([]int32(nil), digest...)
	r.cache.promptStableLen = 0
	r.cache.probeAside = false

	continued := append(append([]int32{}, prompt[:kept.Offset]...), 7001, 7002)
	hit := r.cache.begin(parkSlidingModel{}, continued, key, false)
	if hit == nil || hit.aside != nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := -1, false
		aside := hit != nil && hit.aside != nil
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v aside=%v want %d", cached, fast, aside, kept.Offset)
	}
}

// aux:digest on gemma4:26b-optiq was 26116 tokens while the Hermes window
// was the prefix the next chat still extended. A longer different key used
// to switchToPath, and that chat then prefilled every token.
func TestLongerSideRequestKeepsHermesPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const sideKey = "aux:digest:6270b44764f80089"
	const model = "park-e2e-longer-side"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.reinstallPark = r.reinstallKVPark
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset <= 0 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}
	resident := rot.Offset()
	if resident <= 0 {
		t.Fatalf("resident offset %d", resident)
	}

	side := make([]int32, resident+32)
	for i := range side {
		side[i] = int32(8000 + i)
	}
	other := r.cache.begin(parkSlidingModel{}, side, sideKey, false)
	if other == nil || other.aside == nil || other.cachedPrefix != 0 || other.caches[0] == cache.Cache(rot) {
		t.Fatal("longer side request prefilled on the hermes caches")
	}
	probe, ok := other.caches[0].(*cache.KVCache)
	if !ok {
		t.Fatalf("probe cache %T", other.caches[0])
	}
	n := kept.Offset + 16
	k := mlx.FromValues(parkKVData(n, 4), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	v := mlx.FromValues(parkKVData(n, 4.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
	mlx.Eval(k, v)
	probe.Update(nil, k, v)
	if probe.Offset() <= kept.Offset {
		t.Fatalf("probe offset %d did not pass the hermes file %d", probe.Offset(), kept.Offset)
	}
	longer := make([]int32, n)
	for i := range longer {
		longer[i] = int32(8000 + i)
	}
	r.cache.lastPromptCacheKey = sideKey
	r.cache.lastSessionInputs = longer
	r.cache.promptStableLen = 0
	r.cache.unkeyedRequest = false
	r.checkpointLiveKV()
	mid, err := readKVParkMeta(model)
	if err != nil || mid == nil || mid.Offset != kept.Offset || mid.PromptCacheKey != key {
		t.Fatalf("longer side checkpoint replaced park offset=%v key=%v", metaOffset(mid), afterKey(mid))
	}
	r.parkBeforeDone(other)
	if rot.Offset() != resident {
		t.Fatalf("longer side request moved the hermes window to %d", rot.Offset())
	}
	if r.cache.lastPromptCacheKey != key {
		t.Fatalf("close left key %q", r.cache.lastPromptCacheKey)
	}
	still, err := readKVParkMeta(model)
	if err != nil || still == nil || still.Offset != kept.Offset || still.PromptCacheKey != key {
		t.Fatalf("longer side request replaced park offset=%v key=%v", metaOffset(still), afterKey(still))
	}

	continued := append(append([]int32{}, prompt[:kept.Offset]...), 7001, 7002)
	hit := r.cache.begin(parkSlidingModel{}, continued, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("after longer side request cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

// A load whose cache list does not match the file used to delete the
// park. The Hermes prefix was gone, and the retry prefilled every token.
func TestLayerMismatchKeepsParkFile(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-layer-mismatch"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	r.cache.reinstallPark = r.reinstallKVPark
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset <= 0 {
		t.Fatalf("park offset=%v err=%v", metaOffset(kept), err)
	}

	r.cache.caches = []cache.Cache{rot}
	if err := r.restoreKVPark(); err == nil {
		t.Fatal("layer mismatch restored")
	}
	still, err := readKVParkMeta(model)
	if err != nil || still == nil || still.Offset != kept.Offset || still.PromptCacheKey != key {
		t.Fatalf("mismatch deleted park offset=%v key=%v err=%v", metaOffset(still), afterKey(still), err)
	}

	r.cache.caches = []cache.Cache{rot, dense}
	if err := r.restoreKVPark(); err != nil {
		t.Fatal(err)
	}
	next := append(append([]int32{}, prompt[:kept.Offset]...), 7001, 7002)
	hit := r.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("after mismatch cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

func rewriteParkCacheKey(model, key string) error {
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil {
		if err == nil {
			err = errors.New("missing park file")
		}
		return err
	}
	meta.PromptCacheKey = key
	body, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(mlxKVParkDir(model), "park.json"), body, 0o600)
}

func TestUnkeyedRequestDoesNotReplaceSessionPark(t *testing.T) {
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-unkeyed"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset < 64 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}

	// The 60s gemma calls have no prompt cache key. Prefilling them must not
	// publish their KV under the Hermes key.
	r.cache.unkeyedRequest = true
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	other := make([]int32, promptLen)
	for i := range other {
		other[i] = int32(5000 + i)
	}
	otherRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	otherDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer otherRot.Free()
	defer otherDense.Free()
	r.cache.caches = []cache.Cache{otherRot, otherDense}
	parkFeedBoth(t, otherRot, otherDense, promptLen, 9)
	r.checkpointLiveKV()
	skipped, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if skipped.Parked || skipped.Reason != "unkeyed request" {
		t.Fatalf("unkeyed park %+v", skipped)
	}
	after, err := readKVParkMeta(model)
	if err != nil || after == nil || after.Offset != kept.Offset || after.PromptCacheKey != key || after.Tokens[0] != kept.Tokens[0] {
		t.Fatalf("unkeyed request replaced park offset=%v key=%v", metaOffset(after), afterKey(after))
	}
}

func TestUnkeyedBeginKeepsKeyedPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 40
	const key = "hermes:20260922_223259_a963cf0f"
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	var c kvCache
	c.caches = []cache.Cache{rot, dense}
	session := c.begin(parkSlidingModel{}, prompt, key, false)
	parkFeedBoth(t, rot, dense, promptLen, 1)
	session.close()
	if rot.Offset() != promptLen || c.lastPromptCacheKey != key || len(c.lastSessionInputs) != promptLen {
		t.Fatalf("keyed session offset=%d key=%q inputs=%d", rot.Offset(), c.lastPromptCacheKey, len(c.lastSessionInputs))
	}

	other := make([]int32, 8)
	for i := range other {
		other[i] = int32(5000 + i)
	}
	probe := c.begin(parkSlidingModel{}, other, "", false)
	if probe == nil || probe.aside == nil {
		t.Fatal("unkeyed begin used the resident caches")
	}
	if !c.probeAside {
		t.Fatal("unkeyed begin did not mark the probe caches")
	}
	if rot.Offset() != promptLen {
		t.Fatalf("unkeyed begin moved the keyed prefix to %d", rot.Offset())
	}
	// The pipeline sets this after begin, before the probe prefills.
	c.unkeyedRequest = true
	if len(probe.caches) == 0 || probe.caches[0] == cache.Cache(rot) || probe.caches[0] == cache.Cache(dense) {
		t.Fatal("unkeyed begin did not swap in fresh caches")
	}
	probe.close()
	if c.probeAside {
		t.Fatal("close left speculation pointed at the probe caches")
	}
	if c.unkeyedRequest {
		t.Fatal("unkeyed close left the keyed prefix unmarked for park")
	}
	if c.minCacheOffset() != promptLen || c.lastPromptCacheKey != key || len(c.lastSessionInputs) != promptLen {
		t.Fatalf("close dropped the keyed prefix offset=%d key=%q inputs=%d", c.minCacheOffset(), c.lastPromptCacheKey, len(c.lastSessionInputs))
	}
	if len(c.caches) != 2 || c.caches[0] != cache.Cache(rot) || c.caches[1] != cache.Cache(dense) {
		t.Fatal("close did not restore the keyed caches")
	}

	next := append(append([]int32{}, prompt...), 9001, 9002)
	hit := c.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || hit.cachedPrefix < promptLen-1 {
		cached := 0
		if hit != nil {
			cached = hit.cachedPrefix
		}
		t.Fatalf("keyed turn after unkeyed probe cached=%d want >=%d", cached, promptLen-1)
	}
	hit.close()
}

func TestLivePrefixSurvivesUnrelatedTrie(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 40
	const key = "hermes:20260922_223259_a963cf0f"
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	var c kvCache
	c.caches = []cache.Cache{rot, dense}
	session := c.begin(parkSlidingModel{}, prompt, key, false)
	parkFeedBoth(t, rot, dense, promptLen, 1)
	session.close()
	if rot.Offset() != promptLen || len(c.lastSessionInputs) != promptLen {
		t.Fatalf("offset=%d inputs=%d", rot.Offset(), len(c.lastSessionInputs))
	}
	other := make([]int32, 8)
	for i := range other {
		other[i] = int32(8000 + i)
	}
	c.root = &trieNode{lastUsed: time.Now()}
	leaf := c.root.appendChild(c.key(other), len(other))
	c.activePath = []*trieNode{c.root, leaf}

	next := append(append([]int32{}, prompt...), 9001, 9002)
	hit := c.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || hit.cachedPrefix < promptLen-1 {
		cached := 0
		if hit != nil {
			cached = hit.cachedPrefix
		}
		t.Fatalf("cached=%d want >=%d", cached, promptLen-1)
	}
	if rot.Offset() != promptLen {
		t.Fatalf("begin moved the prefix to %d", rot.Offset())
	}
	hit.close()
}

func TestClobberedLiveReloadsParkedPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-clobber"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset < 64 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}

	// The unkeyed prefill left a shorter cache and a trie path that is not
	// this session. The saved token list still looks like a prefix, which
	// used to skip the park file.
	wrongRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	wrongDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer wrongRot.Free()
	defer wrongDense.Free()
	const wrongN = 40
	parkFeedBoth(t, wrongRot, wrongDense, wrongN, 9)
	r.cache.caches = []cache.Cache{wrongRot, wrongDense}
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	// Drop the parked trie node. Resume has to come from the file, which
	// livePrefixCovers used to skip.
	r.cache.root = nil
	r.cache.activePath = nil
	r.cache.ensureRoot()
	other := make([]int32, wrongN)
	for i := range other {
		other[i] = int32(5000 + i)
	}
	leaf := r.cache.root.appendChild(r.cache.key(other), wrongN)
	r.cache.activePath = []*trieNode{r.cache.root, leaf}
	r.cache.reinstallPark = r.reinstallKVPark

	next := append(append([]int32{}, prompt...), 9001, 9002)
	hit := r.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

// A finished turn leaves the cache past the prompt. The trie has no
// snapshot at the stable prefix, so the next request cannot rewind.
// The park file is that prefix. Loading it is what stops the retry
// from prefilling the session until the client times out.
func TestGeneratedTailReloadsParkedPrefix(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen, stable, gen = 32, 80, 64, 10
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-past-prompt"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	parkFeedBoth(t, rot, dense, stable, 1)
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.promptStableLen = stable
	r.cache.ensureRoot()
	parked, err := r.parkKV()
	if err != nil || !parked.Parked || parked.Offset != stable {
		t.Fatalf("park %+v err=%v", parked, err)
	}

	parkFeedBoth(t, rot, dense, promptLen-stable+gen, 2)
	if rot.Offset() != promptLen+gen || dense.Offset() != promptLen+gen {
		t.Fatalf("live rot=%d dense=%d want %d", rot.Offset(), dense.Offset(), promptLen+gen)
	}
	// The exit park did not rewind, and the path has no snapshot. The
	// token list still matches the prompt, which used to count as the
	// file already being resident.
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.root = nil
	r.cache.activePath = nil
	r.cache.ensureRoot()
	node := r.cache.root.appendChild(r.cache.key(prompt), promptLen)
	r.cache.activePath = []*trieNode{r.cache.root, node}
	r.cache.reinstallPark = r.reinstallKVPark

	next := append(append([]int32{}, prompt...), 11, 12, 13)
	hit := r.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix < stable {
		cached, fast := -1, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want >=%d", cached, fast, stable)
	}
}

func TestParkInstallRetriesUntilTheFileChanges(t *testing.T) {
	r := &Runner{}
	created := time.Date(2026, 12, 16, 14, 29, 0, 0, time.UTC)
	meta := &kvParkFile{Offset: 65968, Created: created}
	if r.parkInstallBlocked(meta) {
		t.Fatal("blocked before any failure")
	}
	r.noteParkInstallFailed(meta)
	if r.parkInstallBlocked(meta) {
		t.Fatal("one failed install must be retried")
	}
	r.noteParkInstallFailed(meta)
	if !r.parkInstallBlocked(meta) {
		t.Fatal("same file failed twice and would be dequantized on every turn")
	}
	// The timed-out prefill wrote a checkpoint. That file is the resume point.
	checkpoint := &kvParkFile{Offset: 8192, Created: created.Add(time.Minute)}
	if r.parkInstallBlocked(checkpoint) {
		t.Fatal("a newer checkpoint was skipped")
	}
}

// cancelAfterChunkModel feeds the KV caches, then cancels once the first
// prefill chunk has landed. That chunk has to park the prefix before it
// tries to tell the client; a status send with no reader must not be
// required for the file to exist.
type cancelAfterChunkModel struct {
	parkSlidingModel
	cancel context.CancelFunc
	window int
	chunks int
}

func (m *cancelAfterChunkModel) SlidingWindowSize() int {
	if m == nil || m.window <= 0 {
		return 16
	}
	return m.window
}

func (m *cancelAfterChunkModel) Forward(b *batch.Batch, caches []cache.Cache) *mlx.Array {
	n := 0
	if b != nil && len(b.SeqQueryLens) > 0 {
		n = int(b.SeqQueryLens[0])
	}
	if n > 0 && len(caches) >= 2 {
		rot, _ := caches[0].(*cache.RotatingKVCache)
		dense, _ := caches[1].(*cache.KVCache)
		if rot != nil && dense != nil {
			base := float32(m.chunks + 1)
			k1 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			v1 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			k2 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			v2 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			mlx.Eval(k1, v1, k2, v2)
			rot.Update(nil, k1, v1)
			dense.Update(nil, k2, v2)
		}
	}
	m.chunks++
	if m.chunks == 1 && m.cancel != nil {
		m.cancel()
	}
	return nil
}

// A client that gives up after the first chunk must leave that prefix on
// disk. The retry is a new process: empty caches, same key, same tokens.
// cachedPrefix 0 is the 65975-token cold prefill.
func TestClientCancelDuringPrefillParksTheChunk(t *testing.T) {
	runtime.LockOSThread()
	t.Setenv("OLLAMA_MLX_PREFILL_CHUNK", "32")
	const window, promptLen, chunk = 32, 80, 32
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-cancel-chunk"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mdl := &cancelAfterChunkModel{cancel: cancel, window: 16}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: mdl, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(mdl, prompt, key, false)
	r.cache.unkeyedRequest = false
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.promptStableLen = promptLen

	// Nobody reads this. The client is already gone, so prefill must not
	// block in the status send before it returns the cancelled chunk.
	_, _, _, err := r.prefill(ctx, Request{
		Responses:         make(chan CompletionResponse),
		CompletionRequest: CompletionRequest{PromptCacheKey: key, PromptStableLen: promptLen},
		Tokens:            prompt,
	}, session, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
	if mdl.chunks != 1 {
		t.Fatalf("chunks %d want 1", mdl.chunks)
	}
	if rot.Offset() != chunk || dense.Offset() != chunk {
		t.Fatalf("live rot=%d dense=%d want %d", rot.Offset(), dense.Offset(), chunk)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset != chunk {
		t.Fatalf("checkpoint %+v err=%v", meta, err)
	}

	// The exit park must not replace that prefix with nothing.
	r.parkBeforeDone(session)
	meta, err = readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset < chunk {
		t.Fatalf("exit park %+v err=%v", meta, err)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: mdl, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	next := append(append([]int32{}, prompt...), 11)
	hit := r2.cache.begin(mdl, next, key, false)
	if hit == nil || hit.cachedPrefix < chunk {
		cached := -1
		if hit != nil {
			cached = hit.cachedPrefix
		}
		t.Fatalf("retry cold-prefilled cached=%d want >=%d", cached, chunk)
	}
}

// cancelPastStableModel feeds every chunk, and cancels once the cache
// has crossed the stable prefix. That happens on the last chunk: the
// live offset is inside the generation stub, and the checkpoint at the
// end of the chunk refuses to publish it.
type cancelPastStableModel struct {
	parkSlidingModel
	cancel context.CancelFunc
	stable int
	window int
	chunks int
}

func (m *cancelPastStableModel) SlidingWindowSize() int {
	if m == nil || m.window <= 0 {
		return 16
	}
	return m.window
}

func (m *cancelPastStableModel) Forward(b *batch.Batch, caches []cache.Cache) *mlx.Array {
	n := 0
	if b != nil && len(b.SeqQueryLens) > 0 {
		n = int(b.SeqQueryLens[0])
	}
	var rot *cache.RotatingKVCache
	if n > 0 && len(caches) >= 2 {
		rot, _ = caches[0].(*cache.RotatingKVCache)
		dense, _ := caches[1].(*cache.KVCache)
		if rot != nil && dense != nil {
			base := float32(m.chunks + 1)
			k1 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			v1 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			k2 := mlx.FromValues(parkKVData(n, base), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			v2 := mlx.FromValues(parkKVData(n, base+0.2), 1, 1, n, 64).AsType(mlx.DTypeBFloat16)
			mlx.Eval(k1, v1, k2, v2)
			rot.Update(nil, k1, v1)
			dense.Update(nil, k2, v2)
		}
	}
	m.chunks++
	if m.cancel != nil && rot != nil && rot.Offset() > m.stable {
		m.cancel()
	}
	return nil
}

// The client gives up on the chunk that crosses the generation stub.
// The file has to stop on the stable prefix. Parking the stub makes the
// next turn free the sliding window and cold-prefill.
func TestLastChunkCancelParksTheStablePrefix(t *testing.T) {
	runtime.LockOSThread()
	t.Setenv("OLLAMA_MLX_PREFILL_CHUNK", "32")
	const window, promptLen, stable = 32, 80, 70
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-last-chunk-stable"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	mdl := &cancelPastStableModel{cancel: cancel, stable: stable, window: 16}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: mdl, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(mdl, prompt, key, false)
	r.cache.unkeyedRequest = false
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.promptStableLen = stable

	_, _, _, err := r.prefill(ctx, Request{
		CompletionRequest: CompletionRequest{PromptCacheKey: key, PromptStableLen: stable},
		Tokens:            prompt,
	}, session, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
	if rot.Offset() <= stable {
		t.Fatalf("last chunk did not cross the stub, offset=%d", rot.Offset())
	}

	r.parkBeforeDone(session)
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Offset <= 0 || meta.Offset > stable {
		t.Fatalf("park %+v err=%v want a prefix of %d", meta, err, stable)
	}
	if rot.Offset() > stable || dense.Offset() > stable {
		t.Fatalf("exit park left the stub in the live cache rot=%d dense=%d", rot.Offset(), dense.Offset())
	}

	next := append(append([]int32{}, prompt[:stable]...), 9001, 9002)
	r.cache.reinstallPark = r.reinstallKVPark
	same := r.cache.begin(mdl, next, key, false)
	if same == nil || !same.fastPath || same.cachedPrefix <= 0 || same.cachedPrefix > stable {
		cached, fast := 0, false
		if same != nil {
			cached, fast = same.cachedPrefix, same.fastPath
		}
		t.Fatalf("same process cached=%d fast=%v want a prefix of %d", cached, fast, stable)
	}

	rot2 := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense2 := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot2.Free()
	defer dense2.Free()
	r2 := &Runner{Model: parkSlidingModel{}, modelName: model}
	r2.cache.caches = []cache.Cache{rot2, dense2}
	r2.cache.reinstallPark = r2.reinstallKVPark
	hit := r2.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != meta.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("reloaded cached=%d fast=%v want file %d", cached, fast, meta.Offset)
	}
}

func TestCancelledRetryLeavesTheParkedSession(t *testing.T) {
	r := &Runner{}
	r.cache.lastPromptCacheKey = "hermes:20260922_223259_a963cf0f"
	r.cache.lastSessionInputs = []int32{1, 2, 3, 4}
	r.cache.promptStableLen = 4
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	err := r.TextGenerationPipeline(ctx, Request{
		CompletionRequest: CompletionRequest{PromptCacheKey: r.cache.lastPromptCacheKey},
		Tokens:            []int32{1, 2, 3, 4, 9},
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("err %v", err)
	}
	if r.cache.lastPromptCacheKey != "hermes:20260922_223259_a963cf0f" || len(r.cache.lastSessionInputs) != 4 || r.cache.promptStableLen != 4 {
		t.Fatalf("session changed: key %q inputs %v stable %d", r.cache.lastPromptCacheKey, r.cache.lastSessionInputs, r.cache.promptStableLen)
	}
}

func TestStableLenForParkSnapshotsTheStubBoundary(t *testing.T) {
	const promptLen = 65975
	stub := []int32{105, 4368, 107, 100, 45518, 107, 101}
	tokens := make([]int32, promptLen)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	copy(tokens[len(tokens)-len(stub):], stub)
	stable := stableLenForPark(0, tokens, [][]int32{stub})
	if stable != promptLen-len(stub) {
		t.Fatalf("stable %d want %d", stable, promptLen-len(stub))
	}
	offsets := withStablePrefixSnapshot(nil, stable, promptLen)
	if len(offsets) != 1 || offsets[0] != stable {
		t.Fatalf("snapshot offsets %v want [%d]", offsets, stable)
	}
	// A boundary the server already computed stays. The stub trim must not
	// move a shorter prefix the next turn still replays.
	if got := stableLenForPark(64000, tokens, [][]int32{stub}); got != 64000 {
		t.Fatalf("server stable %d", got)
	}
}

func TestSessionParkMaxStopsBeforeGenStub(t *testing.T) {
	stub := []int32{105, 4368, 107, 100, 45518, 107, 101}
	tokens := make([]int32, 80)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	copy(tokens[len(tokens)-len(stub):], stub)
	// The short tail is also a suffix. The longer stub is the one the next
	// turn replaces; trimming only the short tail would still publish the rest.
	short := []int32{107, 101}
	r := &Runner{}
	r.cache.lastSessionInputs = tokens
	r.genStubTails = [][]int32{short, stub}

	if got := r.sessionParkMax(0); got != len(tokens)-len(stub) {
		t.Fatalf("park max %d want %d", got, len(tokens)-len(stub))
	}

	// Standalone Encode prepended a BOS that is not in the prompt.
	withBOS := append([]int32{2}, stub...)
	r.genStubTails = [][]int32{withBOS}
	if got := r.sessionParkMax(0); got != len(tokens)-len(stub) {
		t.Fatalf("bos drop park max %d want %d", got, len(tokens)-len(stub))
	}

	// The server already named the boundary. Do not trim a second time.
	r.cache.promptStableLen = 40
	if got := r.sessionParkMax(0); got != 40 {
		t.Fatalf("stable len park max %d want 40", got)
	}

	r.cache.promptStableLen = 0
	r.genStubTails = [][]int32{{999, 998, 997}}
	if got := r.sessionParkMax(0); got != len(tokens) {
		t.Fatalf("unmatched stub park max %d want %d", got, len(tokens))
	}
}

// PromptStableLen 0 used to leave a park file that ends inside the generation
// stub. sessionParkMax trims that stub, but the keep-longer check was given
// the zero stable length, so it treated the stub file as a longer prefix and
// left it in place. The next load restores that window and then cold-prefills
// because the next turn does not replay the stub.
func TestStubFileIsNotKeptWhenStableLenIsZero(t *testing.T) {
	stub := []int32{105, 4368, 107, 100, 45518, 107, 101}
	tokens := make([]int32, 80)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	copy(tokens[len(tokens)-len(stub):], stub)
	const (
		model = "gemma4:26b-optiq-stubcap"
		key   = "hermes:20260922_223259_a963cf0f"
	)
	stable := len(tokens) - len(stub)
	stubOff := len(tokens) - 1
	dir := mlxKVParkDir(model)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	meta := kvParkFile{
		Version:        mlxKVParkVersion,
		Model:          model,
		PromptCacheKey: key,
		Tokens:         append([]int32(nil), tokens[:stubOff]...),
		Offset:         stubOff,
		Created:        time.Now().UTC(),
	}
	body, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "park.json"), body, 0o600); err != nil {
		t.Fatal(err)
	}

	r := &Runner{Model: parkCapModel{}, modelName: model}
	r.cache.lastSessionInputs = tokens
	r.cache.lastPromptCacheKey = key
	r.cache.promptStableLen = 0
	r.genStubTails = [][]int32{stub}
	r.cache.caches = []cache.Cache{offsetCache{off: stable}}
	if got := r.sessionParkMax(0); got != stable {
		t.Fatalf("park max %d want %d", got, stable)
	}

	res, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if res.Reason == "longer prefix parked" || res.Reason == "already parked" {
		t.Fatalf("stub file kept: %+v", res)
	}
	if res.Reason != "layer 0 cannot park" {
		t.Fatalf("park %+v, want the stub file replaced", res)
	}
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil {
		t.Fatalf("meta %v err %v", kept, err)
	}
	if kept.Offset != stubOff {
		t.Fatalf("file offset %d changed", kept.Offset)
	}
}

// A quantize or rename that fails must leave the in-memory prefix alone.
// Shortening first made the next turn diverge from the live window, and
// with no file on disk the reload cold-prefilled the session.
func TestFailedParkDoesNotShortenSessionInputs(t *testing.T) {
	tokens := make([]int32, 80)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	const key = "hermes:20260922_223259_a963cf0f"
	r := &Runner{Model: parkCapModel{}, modelName: "park-shorten-fail"}
	r.cache.lastSessionInputs = append([]int32(nil), tokens...)
	r.cache.lastPromptCacheKey = key
	r.cache.promptStableLen = 40
	r.cache.caches = []cache.Cache{offsetCache{off: 40}}

	res, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if res.Parked || res.Reason != "layer 0 cannot park" {
		t.Fatalf("park %+v, want export failure", res)
	}
	if len(r.cache.lastSessionInputs) != len(tokens) {
		t.Fatalf("failed park shortened inputs to %d", len(r.cache.lastSessionInputs))
	}
}

// offsetCache reports one offset and cannot export. parkKV then fails in
// writeParkAt instead of publishing tensors.
type offsetCache struct{ off int }

func (c offsetCache) State() []*mlx.Array              { return nil }
func (c offsetCache) Free()                            {}
func (c offsetCache) Offset() int                      { return c.off }
func (c offsetCache) Snapshot(int) cache.Snapshot      { return nil }
func (c offsetCache) PrepareSnapshots([]int)           {}
func (c offsetCache) TakeSnapshots() []cache.Snapshot  { return nil }
func (c offsetCache) Restore(cache.Snapshot, int) bool { return false }
func (c offsetCache) Merge(cache.Snapshot, cache.Snapshot) cache.Snapshot {
	return nil
}
func (c offsetCache) Split(cache.Snapshot, int) (cache.Snapshot, cache.Snapshot) {
	return nil, nil
}

type parkCapModel struct{}

func (parkCapModel) Forward(*batch.Batch, []cache.Cache) *mlx.Array { return nil }
func (parkCapModel) Unembed(*mlx.Array) *mlx.Array                  { return nil }
func (parkCapModel) NumLayers() int                                 { return 1 }
func (parkCapModel) Tokenizer() *tokenizer.Tokenizer                { return nil }
func (parkCapModel) MaxContextLength() int                          { return 131072 }
func (parkCapModel) LoadWeights(map[string]*mlx.Array) error        { return nil }

var _ base.Model = parkCapModel{}
var _ cache.Cache = offsetCache{}

// A resident prefix that really is the start of this prompt used to win
// even when the park file continued for the rest of the session. The retry
// then prefilled that gap. The file is the prefix the next load has to use.
func TestShortLiveReloadsLongerPark(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 32, 80
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-short-live"
	t.Cleanup(func() {
		os.RemoveAll(mlxKVParkDir(model))
		os.RemoveAll(mlxKVParkDir(model) + ".tmp")
		os.RemoveAll(mlxKVParkDir(model) + ".old")
	})

	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{32, 64, promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen, 1)
	r.cache.promptStableLen = 64
	r.parkBeforeDone(session)
	kept, err := readKVParkMeta(model)
	if err != nil || kept == nil || kept.Offset < 64 || kept.PromptCacheKey != key {
		t.Fatalf("kept offset=%v key=%v err=%v", metaOffset(kept), afterKey(kept), err)
	}

	const shortN = 32
	shortRot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	shortDense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer shortRot.Free()
	defer shortDense.Free()
	parkFeedBoth(t, shortRot, shortDense, shortN, 1)
	r.cache.caches = []cache.Cache{shortRot, shortDense}
	r.cache.root = nil
	r.cache.activePath = nil
	r.cache.ensureRoot()
	leaf := r.cache.root.appendChild(r.cache.key(prompt[:shortN]), shortN)
	r.cache.activePath = []*trieNode{r.cache.root, leaf}
	r.cache.lastPromptCacheKey = key
	r.cache.lastSessionInputs = append([]int32(nil), prompt...)
	r.cache.reinstallPark = r.reinstallKVPark

	next := append(append([]int32{}, prompt...), 9001, 9002)
	hit := r.cache.begin(parkSlidingModel{}, next, key, false)
	if hit == nil || !hit.fastPath || hit.cachedPrefix != kept.Offset {
		cached, fast := 0, false
		if hit != nil {
			cached, fast = hit.cachedPrefix, hit.fastPath
		}
		t.Fatalf("cached=%d fast=%v want %d", cached, fast, kept.Offset)
	}
}

func afterKey(meta *kvParkFile) string {
	if meta == nil {
		return ""
	}
	return meta.PromptCacheKey
}

func firstParkToken(meta *kvParkFile) int32 {
	if meta == nil || len(meta.Tokens) == 0 {
		return -1
	}
	return meta.Tokens[0]
}

func metaOffset(meta *kvParkFile) int {
	if meta == nil {
		return -1
	}
	return meta.Offset
}

func metaBits(meta *kvParkFile) int {
	if meta == nil || len(meta.Layers) == 0 {
		return -1
	}
	return meta.Layers[0].Bits
}

func writeParkStub(t *testing.T, dir, label string, ready bool) {
	t.Helper()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	body := []byte(`{"model":"` + label + `","offset":1,"tokens":[1],"version":1}`)
	if err := os.WriteFile(filepath.Join(dir, "park.json"), body, 0o600); err != nil {
		t.Fatal(err)
	}
	if ready {
		if err := os.WriteFile(filepath.Join(dir, "park.ready"), nil, 0o600); err != nil {
			t.Fatal(err)
		}
	}
}

func parkStubLabel(t *testing.T, dir string) string {
	t.Helper()
	body, err := os.ReadFile(filepath.Join(dir, "park.json"))
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}
	const key = `"model":"`
	i := strings.Index(string(body), key)
	if i < 0 {
		t.Fatalf("label missing in %s", body)
	}
	rest := string(body)[i+len(key):]
	j := strings.IndexByte(rest, '"')
	if j < 0 {
		t.Fatalf("label truncated in %s", body)
	}
	return rest[:j]
}

func cleanupParkDirs(t *testing.T, model string) {
	t.Helper()
	dir := mlxKVParkDir(model)
	t.Cleanup(func() {
		os.RemoveAll(dir)
		os.RemoveAll(mlxKVParkTmpDir(dir))
		os.RemoveAll(mlxKVParkBackupDir(dir))
	})
}

// A kill between deleting the live park and renaming the new one used to
// leave neither. The backup is the file the next load reads.
func TestKVParkRecoverRestoresBackup(t *testing.T) {
	const model = "park-recover-backup"
	cleanupParkDirs(t, model)
	dir := mlxKVParkDir(model)
	writeParkStub(t, mlxKVParkBackupDir(dir), "kept", true)
	writeParkStub(t, mlxKVParkTmpDir(dir), "partial", false)

	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Model != "kept" {
		t.Fatalf("meta=%+v err=%v", meta, err)
	}
	if parkJSONExists(mlxKVParkTmpDir(dir)) || parkJSONExists(mlxKVParkBackupDir(dir)) {
		t.Fatal("leftover temp or backup")
	}
}

// A finished temp that never got renamed is the park. A half-written temp
// must not replace the file already at dir.
func TestKVParkRecoverPromotesReadyTmp(t *testing.T) {
	const model = "park-recover-tmp"
	cleanupParkDirs(t, model)
	dir := mlxKVParkDir(model)
	writeParkStub(t, mlxKVParkTmpDir(dir), "fresh", true)
	writeParkStub(t, mlxKVParkBackupDir(dir), "stale", true)

	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Model != "fresh" {
		t.Fatalf("meta=%+v err=%v", meta, err)
	}
	if parkJSONExists(mlxKVParkBackupDir(dir)) {
		t.Fatal("stale backup kept")
	}
}

func TestKVParkRecoverLeavesPartialTmp(t *testing.T) {
	const model = "park-recover-partial"
	cleanupParkDirs(t, model)
	dir := mlxKVParkDir(model)
	writeParkStub(t, dir, "kept", false)
	writeParkStub(t, mlxKVParkTmpDir(dir), "partial", false)

	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil || meta.Model != "kept" {
		t.Fatalf("meta=%+v err=%v", meta, err)
	}
	if parkJSONExists(mlxKVParkTmpDir(dir)) {
		t.Fatal("partial temp replaced the park")
	}
}

func TestKVParkCommitReplacesDir(t *testing.T) {
	const model = "park-commit-replace"
	cleanupParkDirs(t, model)
	dir := mlxKVParkDir(model)
	writeParkStub(t, dir, "old", true)
	writeParkStub(t, mlxKVParkTmpDir(dir), "new", true)
	if err := commitKVParkDir(dir); err != nil {
		t.Fatal(err)
	}
	if got := parkStubLabel(t, dir); got != "new" {
		t.Fatalf("label=%s", got)
	}
	if parkJSONExists(mlxKVParkTmpDir(dir)) || parkJSONExists(mlxKVParkBackupDir(dir)) {
		t.Fatal("temp or backup left after commit")
	}
}

// Keep-alive is 30 minutes, the same as the park TTL. Confirming the file
// on unload has to reset that clock or the next load deletes it and
// cold-prefills the session.
func TestAlreadyParkedRefreshesTTL(t *testing.T) {
	runtime.LockOSThread()
	const window, promptLen = 8, 16
	const key = "hermes:20260922_223259_a963cf0f"
	const model = "park-e2e-refresh-ttl"
	cleanupParkDirs(t, model)

	rot := cache.NewRotatingKVCacheWithQuant(window, cache.DenseKVQuantConfig())
	dense := cache.NewKVCacheWithQuant(cache.DenseKVQuantConfig())
	defer rot.Free()
	defer dense.Free()
	prompt := make([]int32, promptLen)
	for i := range prompt {
		prompt[i] = int32(i + 1)
	}
	r := &Runner{Model: parkSlidingModel{}, modelName: model}
	r.cache.caches = []cache.Cache{rot, dense}
	session := r.cache.begin(parkSlidingModel{}, prompt, key, false)
	session.schedulePrefillSnapshots([]int{promptLen - 1})
	parkFeedBoth(t, rot, dense, promptLen-1, 1)
	session.close()
	parked, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if !parked.Parked {
		t.Fatalf("park %+v", parked)
	}
	meta, err := readKVParkMeta(model)
	if err != nil || meta == nil {
		t.Fatal(err)
	}
	meta.Created = time.Now().Add(-20 * time.Minute).UTC()
	body, err := json.Marshal(meta)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mlxKVParkDir(model), "park.json"), body, 0o600); err != nil {
		t.Fatal(err)
	}
	again, err := r.parkKV()
	if err != nil {
		t.Fatal(err)
	}
	if again.Parked || again.Reason != "already parked" {
		t.Fatalf("refresh park %+v", again)
	}
	got, err := readKVParkMeta(model)
	if err != nil || got == nil {
		t.Fatal(err)
	}
	if time.Since(got.Created) > time.Minute || got.Offset != parked.Offset {
		t.Fatalf("created %s offset %d", got.Created, got.Offset)
	}
}

func TestCancelActiveStopsTheInFlightRequest(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	r := &Runner{}
	slot := &activeCancel{cancel: cancel}
	r.trackActive(slot)
	r.cancelActive()
	if ctx.Err() == nil {
		t.Fatal("in-flight request still running")
	}
	r.untrackActive(slot)

	ctx2, cancel2 := context.WithCancel(context.Background())
	defer cancel2()
	slot2 := &activeCancel{cancel: cancel2}
	r.trackActive(slot2)
	r.untrackActive(slot)
	r.cancelActive()
	if ctx2.Err() == nil {
		t.Fatal("replacement request was not cancelled")
	}
}

// stepSnap is a non-nil snapshot so rewindCachesKeepingLive takes the
// rotating path. It holds no arrays.
type stepSnap struct{}

func (stepSnap) Size() int                    { return 1 }
func (stepSnap) SetMaterializeHook(func(int)) {}
func (stepSnap) Close()                       {}

// stepCache is a non-dense cache whose Restore succeeds or fails on demand.
type stepCache struct {
	off     int
	restore bool
	freed   bool
}

func (c *stepCache) State() []*mlx.Array             { return nil }
func (c *stepCache) Free()                           { c.freed = true; c.off = 0 }
func (c *stepCache) Offset() int                     { return c.off }
func (c *stepCache) Snapshot(int) cache.Snapshot     { return nil }
func (c *stepCache) PrepareSnapshots([]int)          {}
func (c *stepCache) TakeSnapshots() []cache.Snapshot { return nil }
func (c *stepCache) Restore(_ cache.Snapshot, to int) bool {
	if !c.restore {
		return false
	}
	c.off = to
	return true
}
func (c *stepCache) Merge(cache.Snapshot, cache.Snapshot) cache.Snapshot { return nil }
func (c *stepCache) Split(cache.Snapshot, int) (cache.Snapshot, cache.Snapshot) {
	return nil, nil
}

// A later layer that refuses the snapshot must not leave the earlier layer
// already rewound. The split offsets used to make parkKV skip the write and
// the next turn extend the broken window instead of the parked prefix.
func TestPartialRewindFreesSplitCaches(t *testing.T) {
	moved := &stepCache{off: 80, restore: true}
	stuck := &stepCache{off: 80, restore: false}
	c := &kvCache{caches: []cache.Cache{moved, stuck}}
	node := &trieNode{
		endOffset: 40,
		snapshots: []cache.Snapshot{stepSnap{}, stepSnap{}},
	}
	if c.rewindCachesKeepingLive([]*trieNode{node}, 40) {
		t.Fatal("partial rewind reported success")
	}
	if !moved.freed || moved.Offset() != 0 {
		t.Fatalf("moved layer off=%d freed=%v", moved.Offset(), moved.freed)
	}
	if !stuck.freed || stuck.Offset() != 0 {
		t.Fatalf("stuck layer off=%d freed=%v", stuck.Offset(), stuck.freed)
	}
}

// A miss on the first layer has not moved anything. The live prefix stays so
// parkKV can still write it.
func TestRewindMissBeforeAnyRestoreKeepsLive(t *testing.T) {
	first := &stepCache{off: 80, restore: false}
	second := &stepCache{off: 80, restore: true}
	c := &kvCache{caches: []cache.Cache{first, second}}
	node := &trieNode{
		endOffset: 40,
		snapshots: []cache.Snapshot{stepSnap{}, stepSnap{}},
	}
	if c.rewindCachesKeepingLive([]*trieNode{node}, 40) {
		t.Fatal("first-layer miss reported success")
	}
	if first.freed || second.freed || first.Offset() != 80 || second.Offset() != 80 {
		t.Fatalf("live prefix dropped: first off=%d freed=%v second off=%d freed=%v",
			first.Offset(), first.freed, second.Offset(), second.freed)
	}
}
