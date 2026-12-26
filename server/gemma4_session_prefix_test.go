package server

import (
	"context"
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/tokenizer"
)

// Hermes omits think, and the server turns it on for gemma4. The budget
// sentence is on this request only. The length we park has to be a prefix
// of the next turn's fresh tokenize, or the reload prefills the session.
func TestGemma4ThinkOnParkIsTheNextTurnsPrefix(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	enc := func(s string) []int {
		ids := tok.Encode(s, tok.AddBOS())
		out := make([]int, len(ids))
		for i, id := range ids {
			out[i] = int(id)
		}
		return out
	}
	tokenize := func(_ context.Context, s string) ([]int, error) {
		return enc(s), nil
	}
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	think := &api.ThinkValue{Value: true}
	history := strings.Repeat("The kept session still starts with this sentence. ", 80)
	guidance := "\n\n" + api.OutputBudgetGuidance
	turn1, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history + guidance},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	sent := enc(turn1)
	const key = "hermes:gemma4-park-prefix-test"
	globalMLXPromptChain.invalidate(key)
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })

	n := mlxPromptStableLen(m, key, turn1, sent, tokenize, nil)
	if n <= 0 || n >= len(sent) {
		t.Fatalf("stable len %d sent %d", n, len(sent))
	}
	if len(sent)-n > 512 {
		t.Fatalf("stable len leaves %d tokens; the retry prefills the session", len(sent)-n)
	}

	turn2, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "Still the same session."},
		{Role: "user", Content: "Continue"},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	fresh := enc(turn2)
	if got := intPrefix(fresh, sent[:n]); got != n {
		t.Fatalf("fresh next turn diverges inside the parked prefix at %d of %d", got, n)
	}

	msgs1 := []api.Message{{Role: "user", Content: history + guidance}}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, turn1, msgs1, sent, tokenize, nil)
	msgs2 := []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "Still the same session."},
		{Role: "user", Content: "Continue"},
	}
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, turn2, msgs2, tokenize)
	if !ok {
		t.Fatal("next turn did not splice the parked prefix")
	}
	if got := intPrefix(spliced, sent[:n]); got != n {
		t.Fatalf("splice diverges inside the parked prefix at %d of %d", got, n)
	}
}

// The chat path trims the user message and then appends the budget sentence.
// A tool round on the next request has to start with the tokens that park.
func TestGemma4AppendedBudgetParkSurvivesToolRound(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	enc := func(s string) []int {
		ids := tok.Encode(s, tok.AddBOS())
		out := make([]int, len(ids))
		for i, id := range ids {
			out[i] = int(id)
		}
		return out
	}
	tokenize := func(_ context.Context, s string) ([]int, error) { return enc(s), nil }
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	think := &api.ThinkValue{Value: true}
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "bash",
			Description: "Run a command",
			Parameters:  api.ToolFunctionParameters{Type: "object"},
		},
	}}
	history := strings.Repeat("The kept session still starts with this sentence. ", 40)
	history = strings.TrimRight(history, " ") + "  \n"
	base := []api.Message{
		{Role: "system", Content: "You are Hermes.\n"},
		{Role: "user", Content: history},
	}
	withBudget := api.AppendOutputBudgetGuidance(append([]api.Message{}, base...), 8192)
	turn1, err := renderers.RenderWithRenderer("gemma4-large", withBudget, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	sent := enc(turn1)
	const key = "hermes:gemma4-tool-budget"
	globalMLXPromptChain.invalidate(key)
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	n := mlxPromptStableLen(m, key, turn1, sent, tokenize, nil)
	if n <= 0 || len(sent)-n > 512 {
		t.Fatalf("stable len %d sent %d", n, len(sent))
	}
	follow := api.AppendOutputBudgetGuidance([]api.Message{
		{Role: "system", Content: "You are Hermes.\n"},
		{Role: "user", Content: history},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "bash"},
		}}},
		{Role: "tool", ToolName: "bash", Content: "ok"},
		{Role: "user", Content: "Continue"},
	}, 8192)
	turn2, err := renderers.RenderWithRenderer("gemma4-large", follow, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	fresh := enc(turn2)
	if got := intPrefix(fresh, sent[:n]); got != n {
		t.Fatalf("tool follow-up diverges inside the parked prefix at %d of %d", got, n)
	}
	// The tool round itself is what the following user turn has to resume.
	n2 := mlxPromptStableLen(m, key, turn2, fresh, tokenize, nil)
	if n2 <= 0 || len(fresh)-n2 > 512 {
		t.Fatalf("tool-round stable len %d sent %d", n2, len(fresh))
	}
	turn3, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "system", Content: "You are Hermes.\n"},
		{Role: "user", Content: history},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "bash"},
		}}},
		{Role: "tool", ToolName: "bash", Content: "ok"},
		{Role: "user", Content: "Continue"},
		{Role: "assistant", Content: "Done."},
		{Role: "user", Content: "And the next morning"},
	}, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	if got := intPrefix(enc(turn3), fresh[:n2]); got != n2 {
		t.Fatalf("turn after the tool round diverges inside the parked prefix at %d of %d", got, n2)
	}
}

// The tool assistant's thought is rendered only while it is still the latest
// turn. The next user message drops the block. Parking it makes that
// follow-up miss the file and prefill the session.
func TestGemma4ToolThoughtIsNotParked(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	enc := func(s string) []int {
		ids := tok.Encode(s, tok.AddBOS())
		out := make([]int, len(ids))
		for i, id := range ids {
			out[i] = int(id)
		}
		return out
	}
	tokenize := func(_ context.Context, s string) ([]int, error) { return enc(s), nil }
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors"}}
	think := &api.ThinkValue{Value: true}
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "bash",
			Description: "Run a command",
			Parameters:  api.ToolFunctionParameters{Type: "object"},
		},
	}}
	history := strings.Repeat("The kept session still starts with this sentence. ", 40)
	toolTurn := []api.Message{
		{Role: "system", Content: "You are Hermes."},
		{Role: "user", Content: history},
		{Role: "assistant", Thinking: "Need the file list before answering.", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "bash"},
		}}},
		{Role: "tool", ToolName: "bash", Content: "file1.txt"},
	}
	turn1, err := renderers.RenderWithRenderer("gemma4-large", toolTurn, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(turn1, "Need the file list before answering.") {
		t.Fatalf("tool turn dropped the thought: %q", turn1[len(turn1)-80:])
	}
	sent := enc(turn1)
	const key = "hermes:gemma4-tool-thought"
	globalMLXPromptChain.invalidate(key)
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	n := mlxPromptStableLen(m, key, turn1, sent, tokenize, nil)
	if n <= 0 || n >= len(sent) {
		t.Fatalf("stable len %d sent %d", n, len(sent))
	}
	follow := append(append([]api.Message{}, toolTurn...), api.Message{Role: "user", Content: "Now answer"})
	turn2, err := renderers.RenderWithRenderer("gemma4-large", follow, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(turn2, "Need the file list before answering.") {
		t.Fatal("follow-up still renders the historical thought")
	}
	fresh := enc(turn2)
	if got := intPrefix(fresh, sent[:n]); got != n {
		t.Fatalf("follow-up diverges inside the parked prefix at %d of %d", got, n)
	}
	// The follow-up drops the thought. It splices the stored ids up to the
	// park, not a fresh tokenize of the whole prompt: that tokenize can
	// merge across an earlier splice and miss the file.
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, turn1, toolTurn, sent, tokenize, nil)
	spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, turn2, follow, tokenize)
	if !ok {
		t.Fatal("follow-up did not splice the parked prefix")
	}
	if got := intPrefix(spliced, sent[:n]); got != n {
		t.Fatalf("follow-up splice diverges inside the parked prefix at %d of %d", got, n)
	}
	if len(spliced) <= n {
		t.Fatalf("follow-up splice length %d stopped at the park and dropped the tool call", len(spliced))
	}
	retry, ok := mlxPromptChainTokensForRender(context.Background(), key, turn1, toolTurn, tokenize)
	if !ok {
		t.Fatal("retry did not splice the tool turn")
	}
	if got := intPrefix(retry, sent[:n]); got != n {
		t.Fatalf("retry diverges inside the parked prefix at %d of %d", got, n)
	}
	if len(retry) <= n {
		t.Fatalf("retry splice length %d stopped at the park %d and dropped the tool call", len(retry), n)
	}
	// The follow-up was sent as the splice, not a fresh tokenize. The next
	// morning has to splice those ids. A fresh tokenize of that morning
	// can merge at the splice and miss the park the follow-up wrote.
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, turn2, follow, spliced, tokenize, nil)
	n2 := mlxPromptStableLen(m, key, turn2, spliced, tokenize, nil)
	if n2 <= n || n2 >= len(spliced) {
		t.Fatalf("follow-up park %d splice %d prefix %d", n2, len(spliced), n)
	}
	morningMsgs := append(append([]api.Message{}, follow...),
		api.Message{Role: "assistant", Content: "The directory is listed."},
		api.Message{Role: "user", Content: "And the next morning"},
	)
	turn3, err := renderers.RenderWithRenderer("gemma4-large", morningMsgs, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	morning, ok := mlxPromptChainTokensForRender(context.Background(), key, turn3, morningMsgs, tokenize)
	if !ok {
		t.Fatal("next morning did not splice the follow-up")
	}
	if got := intPrefix(morning, spliced[:n2]); got != n2 {
		t.Fatalf("next morning diverges inside the follow-up park at %d of %d", got, n2)
	}
}

// Think stays on for gemma when Hermes omits it. A finished assistant turn
// resends Thinking. The next user message drops the channel block and the
// chat path prepends that thinking to Content. The park has to stop before
// either edit or the reload does not share a prefix with the follow-up.
func TestGemma4HistoricalThinkingDoesNotMoveThePark(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	enc := func(s string) []int {
		ids := tok.Encode(s, tok.AddBOS())
		out := make([]int, len(ids))
		for i, id := range ids {
			out[i] = int(id)
		}
		return out
	}
	tokenize := func(_ context.Context, s string) ([]int, error) { return enc(s), nil }
	m := &Model{Config: model.ConfigV2{ModelFormat: "safetensors", ModelFamily: "gemma4"}}
	think := &api.ThinkValue{Value: true}
	history := strings.Repeat("The kept session still starts with this sentence. ", 40)
	current := []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "The directory is listed.", Thinking: "Need the file list before answering."},
	}
	current = preservePriorThinkingForRender(current, think)
	turn1, err := renderers.RenderWithRenderer("gemma4-large", current, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(turn1, "<|channel>thought\n") {
		t.Fatal("current assistant dropped the channel thought")
	}
	sent := enc(turn1)
	const key = "hermes:gemma4-historical-think"
	globalMLXPromptChain.invalidate(key)
	t.Cleanup(func() { globalMLXPromptChain.invalidate(key) })
	n := mlxPromptStableLen(m, key, turn1, sent, tokenize, nil)
	if n <= 0 || n >= len(sent) {
		t.Fatalf("stable len %d sent %d", n, len(sent))
	}
	// The history is the bulk of this prompt. A cut in the first half
	// leaves the follow-up to prefill the session.
	if n*2 < len(sent) {
		t.Fatalf("stable len %d is under half of %d", n, len(sent))
	}
	follow := preservePriorThinkingForRender([]api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "The directory is listed.", Thinking: "Need the file list before answering."},
		{Role: "user", Content: "Now answer"},
	}, think)
	if !strings.Contains(follow[1].Content, "<think>") {
		t.Fatal("follow-up did not re-embed historical thinking")
	}
	turn2, err := renderers.RenderWithRenderer("gemma4-large", follow, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(turn2, "Need the file list before answering.") && strings.Contains(turn2, "<|channel>thought\n") {
		t.Fatal("follow-up still renders the channel thought")
	}
	fresh := enc(turn2)
	if got := intPrefix(fresh, sent[:n]); got != n {
		t.Fatalf("follow-up diverges inside the parked prefix at %d of %d", got, n)
	}
	rememberMLXPromptChain(m, map[string]any{"prompt_cache_key": key}, turn1, current, sent, tokenize, nil)
	if spliced, ok := mlxPromptChainTokensForRender(context.Background(), key, turn2, follow, tokenize); ok {
		if len(spliced) < n || intPrefix(spliced, sent[:n]) != n {
			t.Fatalf("splice diverges inside the parked prefix, len=%d park=%d", len(spliced), n)
		}
	}
}

func intPrefix(a, b []int) int {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	i := 0
	for i < n && a[i] == b[i] {
		i++
	}
	return i
}

func loadGemma4LargeTok(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	blobs := os.Getenv("HOME") + "/.ollama/models/blobs/"
	tokJSON := blobs + "sha256-cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
	cfgJSON := blobs + "sha256-bb2981f7996db023f7f650d1b413df9f517490487050c87217355e479822e743"
	modelJSON := blobs + "sha256-93a6df447728146caf09ab1c2f8b9db95e87437a23e52ffabe6fca1d0883b2ad"
	for _, p := range []string{tokJSON, cfgJSON, modelJSON} {
		if _, err := os.Stat(p); err != nil {
			t.Skip(p)
		}
	}
	read := func(p string) []byte {
		t.Helper()
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	tok, err := tokenizer.LoadFromBytesWithConfig(read(tokJSON), &tokenizer.TokenizerConfig{
		TokenizerConfigJSON: read(cfgJSON),
		ConfigJSON:          read(modelJSON),
	})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}
