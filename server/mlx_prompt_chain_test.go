package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

func TestSplitRenderGenStub(t *testing.T) {
	cases := []struct {
		rendered string
		stable   string
		stub     string
	}{
		{"history<|turn>model\n<|channel>thought\n<channel|>", "history", "<|turn>model\n<|channel>thought\n<channel|>"},
		{"history<|turn>model\n", "history", "<|turn>model\n"},
		{"history<|channel>thought\n", "history", "<|channel>thought\n"},
		{"history", "history", ""},
	}
	for _, tc := range cases {
		stable, stub := mlxSplitRenderGenStub(tc.rendered)
		if stable != tc.stable || stub != tc.stub {
			t.Fatalf("rendered %q stable %q stub %q", tc.rendered, stable, stub)
		}
	}
}

func TestDropStandaloneBOSFromSuffix(t *testing.T) {
	prefix := []int{1, 10, 11}
	if got := mlxDropStandaloneBOS(prefix, []int{1, 20, 21}); !slices.Equal(got, []int{20, 21}) {
		t.Fatalf("suffix = %v", got)
	}
	if got := mlxDropStandaloneBOS(prefix, []int{20, 21}); !slices.Equal(got, []int{20, 21}) {
		t.Fatalf("no bos = %v", got)
	}
}

func TestPromptStableBoundaryStopsBeforeTheStub(t *testing.T) {
	sent := make([]int, 600)
	for i := range sent {
		sent[i] = i + 1
	}
	if got := promptStableBoundary(sent, sent[:590]); got != 590 {
		t.Fatalf("stub tail = %d", got)
	}
	replayed := append([]int{sent[0], 99}, sent[2:]...)
	if got := promptStableBoundary(sent, replayed); got != 0 {
		t.Fatalf("early diverge = %d", got)
	}
	if got := promptStableBoundary(sent, sent); got != 0 {
		t.Fatalf("full overlap = %d", got)
	}
	// A new message longer than the stub still shares the parked prefix.
	// Parking the whole prompt keeps the stub and the next load frees it.
	long := make([]int, 20000)
	for i := range long {
		long[i] = i + 1
	}
	if got := promptStableBoundary(long, long[:16000]); got != 16000 {
		t.Fatalf("long shared prefix = %d", got)
	}
	if got := promptStableBoundary(long, long[:10000]); got != 10000 {
		t.Fatalf("half prefix = %d", got)
	}
	if got := promptStableBoundary(long, long[:9000]); got != 0 {
		t.Fatalf("under half = %d", got)
	}
	if got := promptStableBoundary(long, long[:3000]); got != 0 {
		t.Fatalf("short shared prefix = %d", got)
	}
}

func TestBudgetSentenceIsNotTheNextPrefix(t *testing.T) {
	guidance := "\n\n" + api.OutputBudgetGuidance
	first := "history" + guidance + "<turn|>\n<|turn>model\n"
	stable := mlxRenderStablePrefix(first)
	if stable != "history<turn|>\n" {
		t.Fatalf("stable %q", stable)
	}
	raw, _ := mlxSplitRenderGenStub(first)
	next := "history<turn|>\n<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	nextStable := mlxRenderStablePrefix(next)
	if strings.HasPrefix(nextStable, raw) {
		t.Fatal("one-turn guidance stayed on the replayed prefix")
	}
	if !strings.HasPrefix(nextStable, stable) {
		t.Fatalf("next %q does not start with %q", nextStable, stable)
	}
	both := "history\n\n" + api.RequiredToolCallHint + guidance + "<turn|>\n"
	if got := stripEphemeralTail(both); got != "history<turn|>\n" {
		t.Fatalf("both paragraphs: %q", got)
	}
	// The renderer trims the user message. A space before the paragraph
	// is not in the next turn, and parking that token cold-prefills.
	spaced := "history \n\n" + api.OutputBudgetGuidance + "<turn|>\n"
	if got := stripEphemeralTail(spaced); got != "history<turn|>\n" {
		t.Fatalf("trailing space stayed: %q", got)
	}
	earlier := "history" + guidance + "\n\nand then a long explanation that is definitely more than sixty four characters"
	if got := stripEphemeralTail(earlier); got != earlier {
		t.Fatalf("stripped a real sentence: %q", got)
	}
}

func TestChainSplicesWhenHistoryDropsTheBudgetSentence(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-budget"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	guided := []api.Message{{Role: "user", Content: "history" + guidance}}
	globalMLXPromptChain.remember(key, "history<turn|>\n", []int{1, 2}, guided)

	nextMsgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next" + guidance},
	}
	rendered := "history<turn|>\n<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	tok := func(_ context.Context, s string) ([]int, error) {
		if s == "" {
			t.Fatal("empty suffix")
		}
		return []int{8, 9}, nil
	}
	got, ok := mlxPromptChainTokensForRender(context.Background(), key, rendered, nextMsgs, tok)
	if !ok || !slices.Equal(got, []int{1, 2, 8, 9}) {
		t.Fatalf("splice ok=%v tokens=%v", ok, got)
	}
}

func TestPromptStableLenStopsBeforeTheBudgetSentence(t *testing.T) {
	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 4000)
	for i := range sent {
		sent[i] = i + 1
	}
	// 20 guidance tokens, then the 2-token generation stub.
	cut := 4000 - 22
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		case "history<turn|>\n":
			return append([]int(nil), sent[:cut]...), nil
		default:
			t.Fatalf("unexpected tokenize %q", s)
			return nil, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	if got := mlxPromptStableLen(m, "", rendered, sent, tok, nil); got != cut {
		t.Fatalf("stable len %d want %d", got, cut)
	}
}

func TestStableTokensStopBeforeTheBudgetSentence(t *testing.T) {
	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := []int{1, 2, 3, 4, 5, 6, 7}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{6, 7}, nil
		case "history<turn|>\n":
			return []int{1, 2, 5}, nil
		default:
			t.Fatalf("unexpected tokenize %q", s)
			return nil, nil
		}
	}
	got := stableTokensFromSent(rendered, sent, tok)
	if !slices.Equal(got, []int{1, 2}) {
		t.Fatalf("stable tokens %v", got)
	}
}

// A reload has one offset. If that offset still contains the one-turn
// sentence, the next prompt is not a prefix of the file and the sliding
// window cannot rewind, so the session prefills from token 0.
func TestDivergentStripTokenizeStillDropsTheBudgetTail(t *testing.T) {
	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		case "history<turn|>\n":
			return []int{999, 998, 997}, nil
		default:
			t.Fatalf("unexpected tokenize %q", s)
			return nil, nil
		}
	}
	got := stableTokensFromSent(rendered, sent, tok)
	want := 400 - 2 - ephemeralUnalignedTail
	if len(got) != want || !slices.Equal(got, sent[:want]) {
		t.Fatalf("stable tokens len=%d want %d", len(got), want)
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	if n := mlxPromptStableLen(m, "", rendered, sent, tok, nil); n != want {
		t.Fatalf("stable len %d want %d", n, want)
	}
}

func TestStableLenDropsTheBudgetTailWhenTheStubDoesNotMatch(t *testing.T) {
	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{50, 51}, nil
		case "history<turn|>\n":
			return nil, context.Canceled
		default:
			t.Fatalf("unexpected tokenize %q", s)
			return nil, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	want := 400 - ephemeralUnalignedTail
	if n := mlxPromptStableLen(m, "", rendered, sent, tok, nil); n != want {
		t.Fatalf("stable len %d want %d", n, want)
	}
}

// The park stops short of the sentence when the second tokenize misses.
// Those short ids are not the stable text. Splicing them on the next turn
// would drop the end of the history and then miss the parked prefix.
func TestDivergentStripDoesNotSpliceTheShortCut(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-divergent"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	msgs := []api.Message{{Role: "user", Content: "history" + guidance}}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		case "history<turn|>\n":
			return []int{999, 998}, nil
		default:
			t.Fatalf("unexpected tokenize %q", s)
			return nil, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	if _, ok := globalMLXPromptChain.lookup(key); ok {
		t.Fatal("short cut was stored as the history prefix")
	}
	if _, ok := mlxPromptChainTokensForRender(context.Background(), key, rendered, msgs, tok); ok {
		t.Fatal("splice reused the short cut")
	}
}

// This turn's sent ids still start with the previous splice, and a fresh
// tokenize of the stripped text does not. Deleting the chain makes the next
// turn tokenize the history. The park of the spliced ids is then not a
// prefix, and the reload prefills the session.
func TestDivergentTurnKeepsTheChainItExtended(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-keep"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	oldStable := "history<turn|>\n"
	oldMsgs := []api.Message{{Role: "user", Content: "history"}}
	globalMLXPromptChain.remember(key, oldStable, []int{1, 2}, oldMsgs)

	rendered := oldStable + "<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next" + guidance},
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		default:
			return []int{999, 998}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, []int{1, 2}) {
		t.Fatalf("chain tokens=%v ok=%v", got.stableTokens, ok)
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != 2 {
		t.Fatalf("stable len %d want the stored prefix", n)
	}

	next := rendered + "answer2<turn|>\nlater" + guidance + "<turn|>\n<|turn>model\n"
	nextMsgs := append(append([]api.Message{}, msgs...),
		api.Message{Role: "assistant", Content: "answer2"},
		api.Message{Role: "user", Content: "later" + guidance},
	)
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, next, nextMsgs, tok)
	if !ok || len(spliced) < 2 || !slices.Equal(spliced[:2], []int{1, 2}) {
		t.Fatalf("splice ok=%v tokens=%v", ok, spliced)
	}
}

// The new tail tokenizes onto the stored prefix. Remember that longer cut
// so the park and the next splice name the same ids.
func TestDivergentTurnExtendsChainWhenDeltaMatches(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-extend"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	oldStable := "history<turn|>\n"
	delta := "<|turn>model\nanswer<turn|>\nnext<turn|>\n"
	globalMLXPromptChain.remember(key, oldStable, []int{1, 2}, []api.Message{{Role: "user", Content: "history"}})

	rendered := oldStable + "<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	sent[2], sent[3] = 8, 9
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next" + guidance},
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		case delta:
			return []int{8, 9}, nil
		default:
			return []int{999, 998}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, []int{1, 2, 8, 9}) || got.stablePrefix != oldStable+delta {
		t.Fatalf("extended tokens=%v prefix=%q ok=%v", got.stableTokens, got.stablePrefix, ok)
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != 4 {
		t.Fatalf("stable len %d want 4", n)
	}
}

// The new tail matches most of the way and then the sentence tokens
// diverge. The park has to stop on the matching ids. Stopping at the old
// chain makes the retry prefill the rest of the session and time out.
func TestExtendChainKeepsTheMatchingTail(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-tail"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	old := "history<turn|>\n"
	body := "abcdefghij"
	rendered := old + body + guidance + "<turn|>\n<|turn>model\n"
	stable := mlxRenderStablePrefix(rendered)
	if !strings.HasPrefix(stable, old) {
		t.Fatalf("stable %q", stable)
	}
	delta := stable[len(old):]
	globalMLXPromptChain.remember(key, old, []int{1, 2}, []api.Message{{Role: "user", Content: "history"}})

	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	copy(sent[:6], []int{1, 2, 8, 9, 10, 11})
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "abcdefghij"},
		{Role: "user", Content: "next" + guidance},
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{sent[len(sent)-2], sent[len(sent)-1]}, nil
		case stable:
			return []int{999}, nil
		case old + body:
			return []int{1, 2, 8, 9, 10, 11}, nil
		}
		if s == delta || strings.HasPrefix(delta, s) {
			if s == delta {
				return []int{8, 9, 10, 11, 12}, nil
			}
			if s == body {
				return []int{8, 9, 10, 11}, nil
			}
			if len(s) < len(body) {
				if len(s)%2 != 0 {
					return []int{99}, nil
				}
				ids := make([]int, len(s)/2)
				for i := range ids {
					ids[i] = 8 + i
				}
				return ids, nil
			}
			return []int{8, 9, 10, 11, 99}, nil
		}
		return []int{999}, nil
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	wantIDs := []int{1, 2, 8, 9, 10, 11}
	detok := func(_ context.Context, ids []int) (string, error) {
		if slices.Equal(ids, wantIDs) {
			return old + body, nil
		}
		return "", nil
	}
	if p, ids := extendChainPrefix(key, stable, sent, tok, detok); len(ids) == 0 {
		t.Fatalf("extend failed delta=%q", delta)
	} else if p != old+body {
		t.Fatalf("extend prefix %q ids %v delta %q", p, ids, delta)
	}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, rendered, msgs, sent, tok, detok)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, wantIDs) || got.stablePrefix != old+body {
		t.Fatalf("tokens=%v prefix=%q ok=%v", got.stableTokens, got.stablePrefix, ok)
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, detok); n != len(wantIDs) {
		t.Fatalf("stable len %d want %d", n, len(wantIDs))
	}
}

func TestPreciseBudgetCutIsRemembered(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-precise"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := "history" + guidance + "<turn|>\n<|turn>model\n"
	sent := []int{1, 2, 3, 4, 5, 6, 7}
	msgs := []api.Message{{Role: "user", Content: "history" + guidance}}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{6, 7}, nil
		case "history<turn|>\n":
			return []int{1, 2, 5}, nil
		default:
			return []int{8, 9}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, []int{1, 2}) {
		t.Fatalf("precise cut tokens=%v ok=%v", got.stableTokens, ok)
	}
}

func TestStableTokensFromSentDropsTheGenStub(t *testing.T) {
	rendered := "history<|turn>model\n"
	sent := []int{1, 10, 11, 12, 20, 21}
	tok := func(_ context.Context, s string) ([]int, error) {
		if s == "<|turn>model\n" {
			return []int{1, 20, 21}, nil
		}
		t.Fatalf("unexpected tokenize %q", s)
		return nil, nil
	}
	got := stableTokensFromSent(rendered, sent, tok)
	if !slices.Equal(got, []int{1, 10, 11, 12}) {
		t.Fatalf("stable tokens %v", got)
	}
}

func TestStableTokensFromSentKeepsStubWhenFirstTokenMatches(t *testing.T) {
	rendered := "history<|turn>model\n"
	// The prompt and a standalone stub encode can share a first id without
	// that id being a prepended BOS. The stub is already the suffix.
	sent := []int{105, 10, 11, 105, 4368, 107}
	tok := func(_ context.Context, s string) ([]int, error) {
		if s == "<|turn>model\n" {
			return []int{105, 4368, 107}, nil
		}
		t.Fatalf("unexpected tokenize %q", s)
		return nil, nil
	}
	got := stableTokensFromSent(rendered, sent, tok)
	if !slices.Equal(got, []int{105, 10, 11}) {
		t.Fatalf("stable tokens %v", got)
	}
}

func dropPromptChainMemory(key string) {
	globalMLXPromptChain.mu.Lock()
	defer globalMLXPromptChain.mu.Unlock()
	if globalMLXPromptChain.entries == nil {
		return
	}
	if e, ok := globalMLXPromptChain.entries[key]; ok {
		globalMLXPromptChain.totalTokens -= len(e.stableTokens)
		delete(globalMLXPromptChain.entries, key)
	}
}

// The 06:29 load was a fresh tokenize about five hours after the last splice.
// The token IDs in the parked KV are the spliced ones. A chain that expires
// with the runner, or that lives only in this process, makes the next request
// tokenize the whole prompt and miss that KV.
func TestPromptChainSurvivesTheMorningGap(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-chain"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	tokens := []int{11, 22, 33, 44}
	globalMLXPromptChain.remember(key, "stable-prefix-text", tokens, msgs)
	dropPromptChainMemory(key)

	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, tokens) {
		t.Fatalf("restart lookup tokens=%v ok=%v", got.stableTokens, ok)
	}

	got.updatedAt = time.Now().Add(-5 * time.Hour)
	if err := writePromptChainFile(key, got); err != nil {
		t.Fatal(err)
	}
	dropPromptChainMemory(key)
	if _, ok := globalMLXPromptChain.lookup(key); !ok {
		t.Fatal("5h chain was dropped")
	}

	got.updatedAt = time.Now().Add(-25 * time.Hour)
	if err := writePromptChainFile(key, got); err != nil {
		t.Fatal(err)
	}
	dropPromptChainMemory(key)
	if _, ok := globalMLXPromptChain.lookup(key); ok {
		t.Fatal("day-old chain was kept")
	}
}

func TestExpiredChainKeptWhileParkHoldsSession(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	parkRoot := t.TempDir()
	t.Setenv("ZEROLLAMA_MLX_KV_PARK_DIR", parkRoot)
	t.Setenv("ZEROLLAMA_MLX_KV_PARK", "1")
	const key = "hermes:20260922_223259_a963cf0f-parked"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	tokens := []int{11, 22, 33, 44}
	writeAgedChain := func() {
		globalMLXPromptChain.remember(key, "stable-prefix-text", tokens, msgs)
		got, ok := globalMLXPromptChain.lookup(key)
		if !ok {
			t.Fatal("chain was not stored")
		}
		got.updatedAt = time.Now().Add(-25 * time.Hour)
		if err := writePromptChainFile(key, got); err != nil {
			t.Fatal(err)
		}
		dropPromptChainMemory(key)
	}

	writeAgedChain()
	writeParkMeta(t, parkRoot, "gemma4:26b-optiq", "other-session", tokens, time.Now().UTC())
	if _, ok := globalMLXPromptChain.lookup(key); ok {
		t.Fatal("day-old chain kept for a different session's park")
	}

	writeAgedChain()
	writeParkMeta(t, parkRoot, "gemma4:26b-optiq", key, []int{99, 98, 97, 96}, time.Now().UTC())
	if _, ok := globalMLXPromptChain.lookup(key); ok {
		t.Fatal("day-old chain kept for a park that starts with different ids")
	}

	writeAgedChain()
	writeParkMeta(t, parkRoot, "gemma4:26b-optiq", key, tokens, time.Now().UTC())
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, tokens) {
		t.Fatalf("parked session dropped its token ids: %+v ok=%v", got.stableTokens, ok)
	}
	rendered := "stable-prefix-text"
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, rendered, msgs, func(context.Context, string) ([]int, error) {
		t.Fatal("splice tokenized the parked prefix")
		return nil, nil
	})
	if !ok || !slices.Equal(spliced, tokens) {
		t.Fatalf("splice tokens=%v ok=%v", spliced, ok)
	}
}

func TestEvictKeepsChainFileWhileParkHoldsSession(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	parkRoot := t.TempDir()
	t.Setenv("ZEROLLAMA_MLX_KV_PARK_DIR", parkRoot)
	t.Setenv("ZEROLLAMA_MLX_KV_PARK", "1")
	const key = "hermes:20260922_223259_a963cf0f-evict"
	tokens := []int{11, 22, 33, 44}
	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	var extras []string
	t.Cleanup(func() {
		globalMLXPromptChain.invalidate(key)
		for _, k := range extras {
			globalMLXPromptChain.invalidate(k)
		}
	})

	fillUntilEvicted := func(prefix string) {
		t.Helper()
		for i := 0; i < mlxPromptChainMaxEntries; i++ {
			k := fmt.Sprintf("%s-%d", prefix, i)
			extras = append(extras, k)
			globalMLXPromptChain.remember(k, "other", []int{i + 1}, msgs)
		}
	}
	age := func(session string) {
		t.Helper()
		globalMLXPromptChain.mu.Lock()
		e, ok := globalMLXPromptChain.entries[session]
		if ok {
			e.updatedAt = time.Now().Add(-2 * time.Hour)
			globalMLXPromptChain.entries[session] = e
		}
		globalMLXPromptChain.mu.Unlock()
		if !ok {
			t.Fatalf("missing %s", session)
		}
	}

	globalMLXPromptChain.remember(key, "stable-prefix-text", tokens, msgs)
	age(key)
	fillUntilEvicted("drop")
	if _, err := os.Stat(promptChainPath(key)); !os.IsNotExist(err) {
		t.Fatalf("chain file without a park still present: %v", err)
	}

	globalMLXPromptChain.remember(key, "stable-prefix-text", tokens, msgs)
	writeParkMeta(t, parkRoot, "gemma4:26b-optiq", key, tokens, time.Now().UTC())
	age(key)
	fillUntilEvicted("keep")
	if _, err := os.Stat(promptChainPath(key)); err != nil {
		t.Fatalf("parked chain file deleted on eviction: %v", err)
	}
	dropPromptChainMemory(key)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, tokens) {
		t.Fatalf("evicted parked chain tokens=%v ok=%v", got.stableTokens, ok)
	}
}

func writeParkMeta(t *testing.T, root, model, key string, tokens []int, created time.Time) {
	t.Helper()
	sum := sha256.Sum256([]byte(model))
	dir := filepath.Join(root, hex.EncodeToString(sum[:8]))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	body, err := json.Marshal(map[string]any{
		"version":          1,
		"model":            model,
		"prompt_cache_key": key,
		"tokens":           tokens,
		"offset":           len(tokens),
		"created":          created,
	})
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "park.json"), body, 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestRememberDropsChainWhenStubIsNotOnSentIDs(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-fresh"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	globalMLXPromptChain.remember(key, "old-stable", []int{11, 22, 33}, msgs)

	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	rendered := "hello<|turn>model\n<|channel>thought\n<channel|>"
	sent := []int{9, 8, 7, 6}
	tok := func(_ context.Context, s string) ([]int, error) {
		if strings.HasPrefix(s, "<|turn>model") || strings.HasPrefix(s, "<|channel>") {
			return []int{105, 4368}, nil
		}
		return []int{1, 2, 3, 4}, nil
	}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	if _, ok := globalMLXPromptChain.lookup(key); ok {
		t.Fatal("fresh tokenize replaced the parked token ids")
	}
}

func TestRememberKeepsChainWhenSentStillStartsWithIt(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-keep-ids"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	tokens := []int{11, 22, 33}
	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	globalMLXPromptChain.remember(key, "old-stable", tokens, msgs)

	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	// The render does not start with the stored text, so the splice refuses
	// it. The sent ids still do. A later turn that does start with that
	// text has to splice these ids.
	rendered := "different-prefix<|turn>model\n"
	sent := []int{11, 22, 33, 9, 9, 9}
	tok := func(_ context.Context, s string) ([]int, error) {
		if s == "<|turn>model\n" {
			return []int{105}, nil
		}
		return []int{1, 2, 3, 4}, nil
	}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, tokens) {
		t.Fatalf("chain tokens=%v ok=%v", got.stableTokens, ok)
	}
}

func TestThoughtBlockIsNotParkedButRetryKeepsTheToolCall(t *testing.T) {
	thought := "<|channel>thought\nNeed the file list.\n<channel|>"
	tool := "<|tool_call>call:bash{}<tool_call|><|tool_response>response:bash{value:ok}<tool_response|>"
	head := "<|turn>user\nhistory<turn|>\n<|turn>model\n"
	first := head + thought + tool + "<|channel>thought\n"
	// The chain keeps the thought. A retry splices this same turn, and
	// cutting the thought out of that string drops the tool call.
	stable := mlxRenderStablePrefix(first)
	if !strings.Contains(stable, "Need the file list") || !strings.Contains(stable, "call:bash") {
		t.Fatalf("stable dropped the tool turn %q", stable)
	}
	next := head + tool + "<turn|>\n<|turn>user\nNow answer<turn|>\n<|turn>model\n"
	if strings.HasPrefix(mlxRenderStablePrefix(next), stable) {
		t.Fatal("follow-up still starts with the thought")
	}

	tok := func(_ context.Context, s string) ([]int, error) {
		ids := make([]int, len(s))
		for i := range s {
			ids[i] = int(s[i])
		}
		return ids, nil
	}
	sent, err := tok(context.Background(), first)
	if err != nil {
		t.Fatal(err)
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	want, _ := tok(context.Background(), head)
	if n := mlxPromptStableLen(m, "", first, sent, tok, nil); n != len(want) {
		t.Fatalf("stable len %d", n)
	}
	fresh, _ := tok(context.Background(), next)
	if !slices.Equal(fresh[:len(want)], want) {
		t.Fatal("follow-up tokens do not start with the parked prefix")
	}
	quoted := "<|turn>user\nSee <|channel>thought\nold note\n<channel|> please<turn|>\n<|turn>model\nanswer<turn|>\n<|turn>user\nNext<turn|>\n"
	if got := stripTransientThought(quoted); got != quoted {
		t.Fatalf("quoted thought shortened the prefix to %q", got)
	}

	const key = "hermes:20260922_223259_a963cf0f-thought"
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "call"},
	}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, first, msgs, sent, tok, nil)
	retry, ok := mlxPromptChainTokensForRender(context.Background(), key, first, msgs, tok)
	if !ok {
		t.Fatal("retry did not splice")
	}
	toolIDs, _ := tok(context.Background(), "call:bash")
	found := false
	for i := 0; i+len(toolIDs) <= len(retry); i++ {
		if slices.Equal(retry[i:i+len(toolIDs)], toolIDs) {
			found = true
			break
		}
	}
	if !found {
		t.Fatal("retry splice dropped the tool call")
	}
}

func TestFollowUpSplicesStoredIdsWhenFreshTokenizeDiverges(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-diverge"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	head := "<|turn>user\nhistory<turn|>\n<|turn>model\n"
	thought := "<|channel>thought\nNeed the file list.\n<channel|>"
	tool := "<|tool_call>call:bash{}<tool_call|>"
	storedText := head + thought + tool
	follow := head + tool + "<turn|>\n<|turn>user\nNow<turn|>\n<|turn>model\n"
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "call"},
	}
	stored := []int{11, 22, 33, 44, 55, 66, 77}
	globalMLXPromptChain.rememberCut(key, storedText, stored, msgs, 4)
	tok := func(_ context.Context, _ string) ([]int, error) {
		return []int{9, 9, 9, 9}, nil
	}
	followMsgs := append(append([]api.Message{}, msgs...), api.Message{Role: "user", Content: "Now"})
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, follow, followMsgs, tok)
	if !ok || !slices.Equal(spliced[:4], stored[:4]) {
		t.Fatalf("splice ok=%v ids=%v", ok, spliced)
	}
}

// The stub's standalone tokenize is not a suffix, so the precise cut
// fails. The stable text itself still tokenizes to a prefix of the sent
// ids. That prefix is what the park writes. Leaving the chain on the older
// ids makes the next splice retokenize it, the file is not a prefix, and
// the session prefills from the start.
func TestFreshStablePrefixIsParkedWhenStubTokenizeDiverges(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-stub-diverge"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	old := "history<turn|>\n"
	globalMLXPromptChain.remember(key, old, []int{1, 2}, []api.Message{{Role: "user", Content: "history"}})

	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := old + "<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	stable := mlxRenderStablePrefix(rendered)
	if !strings.HasPrefix(stable, old) || strings.HasSuffix(stable, "<|turn>model\n") {
		t.Fatalf("stable %q", stable)
	}
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	park := append([]int(nil), sent[:398]...)
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next" + guidance},
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{900, 901}, nil
		case stable:
			return append([]int(nil), park...), nil
		default:
			return []int{7, 7, 7}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, park) {
		t.Fatalf("chain ok=%v len=%d", ok, len(got.stableTokens))
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != len(park) {
		t.Fatalf("stable len %d want %d", n, len(park))
	}
	next := stable + "<|turn>model\nlater<turn|>\n<|turn>user\nmorning<turn|>\n<|turn>model\n"
	nextMsgs := append(append([]api.Message{}, msgs...),
		api.Message{Role: "assistant", Content: "later"},
		api.Message{Role: "user", Content: "morning"},
	)
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, next, nextMsgs, tok)
	if !ok || len(spliced) < len(park) || !slices.Equal(spliced[:len(park)], park) {
		t.Fatalf("splice ok=%v len=%d", ok, len(spliced))
	}
}

// A fresh tokenize that only shares a prefix of the stable text must not
// extend the park past the chain. The next splice sends the chain, and a
// file that continues past it is not a prefix of that splice.
func TestPartialStableTokenizeDoesNotParkPastTheChain(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-partial-stable"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	old := "history<turn|>\n"
	globalMLXPromptChain.remember(key, old, []int{1, 2}, []api.Message{{Role: "user", Content: "history"}})

	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := old + "<|turn>model\nanswer<turn|>\nnext" + guidance + "<turn|>\n<|turn>model\n"
	stable := mlxRenderStablePrefix(rendered)
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "answer"},
		{Role: "user", Content: "next" + guidance},
	}
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{900, 901}, nil
		case stable:
			return append(append([]int(nil), sent[:398]...), 999), nil
		default:
			return []int{7, 7, 7}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, msgs, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, []int{1, 2}) {
		t.Fatalf("chain ok=%v tokens=%v", ok, got.stableTokens)
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != 2 {
		t.Fatalf("stable len %d parked past the chain", n)
	}
}

// The follow-up starts with the parked cut and not with the thought. The
// chain becomes that cut, and the park writes the same tokens. A fresh
// tokenize of the new text can share a much longer prefix; parking that
// writes tokens the next splice does not send.
func TestFollowUpParkStopsAtTheThoughtCut(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-replay-cap"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	head := "<|turn>user\nhistory<turn|>\n<|turn>model\n"
	thought := "<|channel>thought\nNeed the file list.\n<channel|>"
	storedText := head + thought + "<|tool_call>call:bash{}<tool_call|>"
	stored := []int{11, 22, 33, 44, 55, 66, 77}
	msgs := []api.Message{
		{Role: "user", Content: "history"},
		{Role: "assistant", Content: "call"},
	}
	globalMLXPromptChain.rememberCut(key, storedText, stored, msgs, 4)

	guidance := "\n\n" + api.OutputBudgetGuidance
	rendered := head + "<|tool_call>call:bash{}<tool_call|><turn|>\n<|turn>user\nNow" + guidance + "<turn|>\n<|turn>model\n"
	stable := mlxRenderStablePrefix(rendered)
	sent := make([]int, 400)
	for i := range sent {
		sent[i] = i + 1
	}
	copy(sent[:4], stored[:4])
	follow := append(append([]api.Message{}, msgs...), api.Message{Role: "user", Content: "Now" + guidance})
	tok := func(_ context.Context, s string) ([]int, error) {
		switch s {
		case "<|turn>model\n":
			return []int{900, 901}, nil
		case stable:
			return append(append([]int(nil), sent[:398]...), 999), nil
		default:
			return []int{7, 7, 7}, nil
		}
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	opts := map[string]any{"prompt_cache_key": key}
	rememberMLXPromptChain(m, opts, rendered, follow, sent, tok, nil)
	got, ok := globalMLXPromptChain.lookup(key)
	if !ok || !slices.Equal(got.stableTokens, stored[:4]) || got.replayLen != 0 || got.stablePrefix != head {
		t.Fatalf("chain ok=%v prefix=%q tokens=%v replay=%d", ok, got.stablePrefix, got.stableTokens, got.replayLen)
	}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != len(got.stableTokens) {
		t.Fatalf("park %d and chain %d are different prefixes", n, len(got.stableTokens))
	}
	next := stable + "<|turn>model\nlater<turn|>\n<|turn>user\nmorning<turn|>\n<|turn>model\n"
	nextMsgs := append(append([]api.Message{}, follow...),
		api.Message{Role: "assistant", Content: "later"},
		api.Message{Role: "user", Content: "morning"},
	)
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, next, nextMsgs, tok)
	if !ok || len(spliced) < 4 || !slices.Equal(spliced[:4], stored[:4]) {
		t.Fatalf("splice ok=%v ids=%v", ok, spliced)
	}
}

func TestStableLenStopsAtChainWhenRenderDiverges(t *testing.T) {
	t.Setenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR", t.TempDir())
	const key = "hermes:20260922_223259_a963cf0f-stable-len"
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	tokens := []int{11, 22, 33}
	msgs := []api.Message{{Role: "user", Content: "keep the prefix"}}
	globalMLXPromptChain.remember(key, "old-stable", tokens, msgs)

	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	rendered := "different-prefix<|turn>model\n"
	tok := func(_ context.Context, s string) ([]int, error) {
		if s == "<|turn>model\n" {
			return []int{105}, nil
		}
		return []int{1, 2, 3, 4}, nil
	}
	sent := []int{11, 22, 33, 9, 9, 9}
	if n := mlxPromptStableLen(m, key, rendered, sent, tok, nil); n != len(tokens) {
		t.Fatalf("stable len=%d", n)
	}
	other := []int{8, 7, 6, 5}
	if n := mlxPromptStableLen(m, key, rendered, other, tok, nil); n != 0 {
		t.Fatalf("divergent stable len=%d", n)
	}
}
