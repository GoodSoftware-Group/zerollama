package tokenizer

import (
	"os"
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/model/renderers"
)

// The 26b-optiq blobs are local. CI skips this. It checks that the tokens the
// next gemma4-large turn replays still start with a prefix we can park.
func TestGemma4LargeStubIsAParkablePrefix(t *testing.T) {
	blobs := os.Getenv("HOME") + "/.ollama/models/blobs/"
	tokJSON := blobs + "sha256-cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
	cfgJSON := blobs + "sha256-bb2981f7996db023f7f650d1b413df9f517490487050c87217355e479822e743"
	modelJSON := blobs + "sha256-93a6df447728146caf09ab1c2f8b9db95e87437a23e52ffabe6fca1d0883b2ad"
	for _, p := range []string{tokJSON, cfgJSON, modelJSON} {
		if _, err := os.Stat(p); err != nil {
			t.Skip(p)
		}
	}
	tok, err := LoadFromBytesWithConfig(mustRead(t, tokJSON), &TokenizerConfig{
		TokenizerConfigJSON: mustRead(t, cfgJSON),
		ConfigJSON:          mustRead(t, modelJSON),
	})
	if err != nil {
		t.Fatal(err)
	}
	enc := func(s string) []int32 { return tok.Encode(s, tok.AddBOS()) }
	reply := strings.Repeat("The session stays on the parked prefix. ", 40)
	turn1, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{{Role: "user", Content: "Hello"}}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	turn2, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: reply},
		{Role: "user", Content: "Continue the same session"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}

	const stub = "<|turn>model\n<|channel>thought\n<channel|>"
	if !strings.HasSuffix(turn1, stub) || !strings.HasSuffix(turn2, stub) {
		t.Fatalf("renderer suffix\n1:%q\n2:%q", turn1[max(0, len(turn1)-80):], turn2[max(0, len(turn2)-80):])
	}
	stable1 := strings.TrimSuffix(turn1, stub)
	stable2 := strings.TrimSuffix(turn2, stub)
	if !strings.HasPrefix(stable2, stable1) {
		t.Fatal("turn2 stable text does not extend turn1")
	}

	ids1 := enc(turn1)
	stubIDs := enc(stub)
	t.Logf("addBOS=%v turn1=%d sent0=%d stub=%v", tok.AddBOS(), len(ids1), ids1[0], stubIDs)
	if !int32Suffix(ids1, stubIDs) {
		if len(stubIDs) < 2 || !int32Suffix(ids1, stubIDs[1:]) {
			t.Fatalf("generation stub is not a suffix of the sent prompt: stub=%v tail=%v", stubIDs, ids1[max(0, len(ids1)-8):])
		}
		stubIDs = stubIDs[1:]
	}
	if !int32Suffix(ids1, stubIDs) {
		t.Fatalf("generation stub is not a suffix of the sent prompt: stub=%v tail=%v", stubIDs, ids1[max(0, len(ids1)-8):])
	}
	stored := ids1[:len(ids1)-len(stubIDs)]
	suf := enc(stable2[len(stable1):] + stub)
	if len(suf) > 0 && len(stored) > 0 && suf[0] == stored[0] {
		suf = suf[1:]
	}
	spliced := append(append([]int32{}, stored...), suf...)
	if int32LCP(spliced, stored) != len(stored) {
		t.Fatal("splice does not start with the parked stable prefix")
	}
	if !int32Suffix(spliced, stubIDs) {
		t.Fatalf("spliced turn does not end with the stub; tail=%v stub=%v", spliced[max(0, len(spliced)-8):], stubIDs)
	}
	fresh := enc(turn2)
	if got := int32LCP(fresh, stored); got != len(stored) {
		t.Fatalf("fresh turn2 diverges inside the parked prefix at %d of %d", got, len(stored))
	}
	t.Logf("fresh lcp with full turn1=%d of %d", int32LCP(fresh, ids1), len(ids1))

	// The park after this splice is the spliced ids minus the new stub. A
	// reload that fresh-tokenizes the following turn has to start there too.
	parked := spliced[:len(spliced)-len(stubIDs)]
	turn3, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: "Hello"},
		{Role: "assistant", Content: reply},
		{Role: "user", Content: "Continue the same session"},
		{Role: "assistant", Content: "Still here."},
		{Role: "user", Content: "And the next morning"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(turn3, stub) {
		t.Fatal("turn3 missing stub")
	}
	fresh3 := enc(turn3)
	if got := int32LCP(fresh3, parked); got != len(parked) {
		t.Fatalf("fresh turn3 diverges inside the spliced park at %d of %d", got, len(parked))
	}
	if int32LCP(fresh3, spliced) >= len(spliced) {
		t.Fatalf("fresh turn3 includes the previous stub (%d)", len(spliced))
	}
}

// The budget sentence is on this turn only. The tokens up to it have to
// decode to a prefix of the next render, or the chain cannot name the cut
// and the retry prefills the session.
func TestGemma4BudgetCutDecodesToStablePrefix(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	guidance := "\n\n" + api.OutputBudgetGuidance
	withBudget, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: "Hello from the kept session" + guidance},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: "Hello from the kept session"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	const stub = "<|turn>model\n<|channel>thought\n<channel|>"
	if !strings.HasSuffix(withBudget, stub) || !strings.HasSuffix(plain, stub) {
		t.Fatalf("suffix budget=%q plain=%q", withBudget[max(0, len(withBudget)-40):], plain[max(0, len(plain)-40):])
	}
	stableBudget := strings.TrimSuffix(withBudget, stub)
	stablePlain := strings.TrimSuffix(plain, stub)
	sent := tok.Encode(withBudget, tok.AddBOS())
	replayed := tok.Encode(stablePlain, tok.AddBOS())
	n := int32LCP(sent, replayed)
	if n == 0 || n >= len(sent) {
		t.Fatalf("lcp %d sent %d", n, len(sent))
	}
	decoded := tok.Decode(sent[:n])
	t.Logf("lcp=%d sent=%d decoded=%q plainStable=%q", n, len(sent), decoded, stablePlain)
	if decoded == "" || !strings.HasPrefix(stablePlain, decoded) && !strings.HasPrefix(stableBudget, decoded) {
		t.Fatalf("decoded cut is not a prefix of the stable text: %q", decoded)
	}
	again := tok.Encode(decoded, tok.AddBOS())
	if int32LCP(again, sent[:n]) != n && !(len(again) == n+1 && again[0] == sent[0] && int32LCP(again[1:], sent[:n]) == n) {
		t.Fatalf("decoded cut does not retokenize to the parked ids: again=%v want=%v", again, sent[:n])
	}

	// A long history has to keep almost every token. An early diverge
	// parks a handful of ids and the retry prefills the session.
	history := strings.Repeat("The kept session still starts with this sentence. ", 400)
	longBudget, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history + guidance},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	longPlain, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(longBudget, stub) || !strings.HasSuffix(longPlain, stub) {
		t.Fatal("long render missing stub")
	}
	longSent := tok.Encode(longBudget, tok.AddBOS())
	longReplay := tok.Encode(strings.TrimSuffix(longPlain, stub), tok.AddBOS())
	longN := int32LCP(longSent, longReplay)
	if longN < len(longSent)-64 {
		t.Fatalf("long history diverges at %d of %d", longN, len(longSent))
	}
	longText := tok.Decode(longSent[:longN])
	plainStable := strings.TrimSuffix(longPlain, stub)
	if !strings.HasPrefix(plainStable, longText) {
		t.Fatalf("long cut is not a prefix of the next stable text (%d bytes)", len(longText))
	}
	next, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "Still the same session."},
		{Role: "user", Content: "Continue"},
	}, nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(next, stub) {
		t.Fatal("next turn missing stub")
	}
	nextIDs := tok.Encode(next, tok.AddBOS())
	if got := int32LCP(nextIDs, longSent[:longN]); got != longN {
		t.Fatalf("next turn diverges inside the parked cut at %d of %d", got, longN)
	}

	// The runner trims the stub from the sent ids when the server sends no
	// stable length. A long prompt whose stub is not a standalone suffix
	// publishes those tokens, and the next load cannot rewind them.
	stubIDs := tok.Encode(stub, tok.AddBOS())
	if !int32Suffix(longSent, stubIDs) && (len(stubIDs) < 2 || !int32Suffix(longSent, stubIDs[1:])) {
		t.Fatalf("long prompt does not end with the generation stub: stub=%v tail=%v", stubIDs, longSent[max(0, len(longSent)-12):])
	}
}

// Hermes omits think. The server default for gemma4 is on, so the render
// opens with <|turn>system and <|think|> and the generation stub is only
// <|turn>model. The next turn has to start with that parked prefix.
func TestGemma4ThinkOnSessionKeepsParkedPrefix(t *testing.T) {
	tok := loadGemma4LargeTok(t)
	think := &api.ThinkValue{Value: true}
	history := strings.Repeat("The kept session still starts with this sentence. ", 80)
	turn1, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	const stub = "<|turn>model\n"
	if !strings.HasSuffix(turn1, stub) {
		t.Fatalf("think-on suffix %q", turn1[max(0, len(turn1)-60):])
	}
	if strings.Contains(turn1, "<|channel>thought") {
		t.Fatal("think-on render still has the empty thought block")
	}
	ids1 := tok.Encode(turn1, tok.AddBOS())
	stubIDs := tok.Encode(stub, tok.AddBOS())
	if !int32Suffix(ids1, stubIDs) && (len(stubIDs) < 2 || !int32Suffix(ids1, stubIDs[1:])) {
		t.Fatalf("think-on prompt does not end with the stub: stub=%v tail=%v", stubIDs, ids1[max(0, len(ids1)-8):])
	}
	nStub := len(stubIDs)
	if !int32Suffix(ids1, stubIDs) {
		nStub--
	}
	parked := ids1[:len(ids1)-nStub]
	turn2, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", Content: "Still the same session."},
		{Role: "user", Content: "Continue"},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	ids2 := tok.Encode(turn2, tok.AddBOS())
	if got := int32LCP(ids2, parked); got != len(parked) {
		t.Fatalf("think-on next turn diverges inside the parked prefix at %d of %d", got, len(parked))
	}
	// Think-on generation is <|turn>model, and the assistant turn starts
	// with that same marker. The whole previous prompt, stub included, is
	// still a prefix. Trimming it would drop a restore point the next
	// load can use.
	if got := int32LCP(ids2, ids1); got != len(ids1) {
		t.Fatalf("think-on next turn drops the generation marker at %d of %d", got, len(ids1))
	}

	guidance := "\n\n" + api.OutputBudgetGuidance
	withBudget, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history + guidance},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	plain, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
	}, nil, think)
	if err != nil {
		t.Fatal(err)
	}
	sent := tok.Encode(withBudget, tok.AddBOS())
	replayed := tok.Encode(strings.TrimSuffix(plain, stub), tok.AddBOS())
	cut := int32LCP(sent, replayed)
	if cut < len(sent)-64 {
		t.Fatalf("think-on budget sentence diverges at %d of %d", cut, len(sent))
	}
	if got := int32LCP(ids2, sent[:cut]); got != cut {
		t.Fatalf("next turn diverges inside the budget cut at %d of %d", got, cut)
	}

	// A tool round keeps the same system declaration. The follow-up has to
	// start with the prompt that was parked before the tool call, or the
	// agent session cold-prefills after every tool.
	tools := []api.Tool{{
		Type: "function",
		Function: api.ToolFunction{
			Name:        "bash",
			Description: "Run a command",
			Parameters:  api.ToolFunctionParameters{Type: "object"},
		},
	}}
	tool1, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
	}, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	tool2, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "bash"},
		}}},
		{Role: "tool", ToolName: "bash", Content: "ok"},
		{Role: "user", Content: "Continue"},
	}, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	toolIDs1 := tok.Encode(tool1, tok.AddBOS())
	toolIDs2 := tok.Encode(tool2, tok.AddBOS())
	if got := int32LCP(toolIDs2, toolIDs1); got != len(toolIDs1) {
		t.Fatalf("tool follow-up diverges inside the parked prompt at %d of %d", got, len(toolIDs1))
	}

	// The turn that only has the tool result ends on the thinking cue.
	// The next user message closes that turn instead. Parking the cue
	// makes that follow-up miss the file and prefill the session.
	toolCont, err := renderers.RenderWithRenderer("gemma4-large", []api.Message{
		{Role: "user", Content: history},
		{Role: "assistant", ToolCalls: []api.ToolCall{{
			Function: api.ToolCallFunction{Name: "bash"},
		}}},
		{Role: "tool", ToolName: "bash", Content: "ok"},
	}, tools, think)
	if err != nil {
		t.Fatal(err)
	}
	const cue = "<|channel>thought\n"
	if !strings.HasSuffix(toolCont, cue) {
		t.Fatalf("tool continuation suffix %q", toolCont[max(0, len(toolCont)-40):])
	}
	contIDs := tok.Encode(toolCont, tok.AddBOS())
	cueIDs := tok.Encode(cue, tok.AddBOS())
	nCue := len(cueIDs)
	if int32Suffix(contIDs, cueIDs) {
		// standalone encode matches
	} else if len(cueIDs) >= 2 && int32Suffix(contIDs, cueIDs[1:]) {
		nCue--
	} else {
		t.Fatalf("tool continuation does not end with the thinking cue: cue=%v tail=%v", cueIDs, contIDs[max(0, len(contIDs)-8):])
	}
	parkedCont := contIDs[:len(contIDs)-nCue]
	if got := int32LCP(toolIDs2, parkedCont); got != len(parkedCont) {
		t.Fatalf("user follow-up diverges inside the tool-result prefix at %d of %d", got, len(parkedCont))
	}
	if got := int32LCP(toolIDs2, contIDs); got == len(contIDs) {
		t.Fatal("user follow-up still starts with the thinking cue; the park must stop before it")
	}
}

func loadGemma4LargeTok(t *testing.T) *Tokenizer {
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
	tok, err := LoadFromBytesWithConfig(mustRead(t, tokJSON), &TokenizerConfig{
		TokenizerConfigJSON: mustRead(t, cfgJSON),
		ConfigJSON:          mustRead(t, modelJSON),
	})
	if err != nil {
		t.Fatal(err)
	}
	return tok
}

func mustRead(t *testing.T, path string) []byte {
	t.Helper()
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func int32Suffix(sent, stub []int32) bool {
	if len(stub) == 0 || len(stub) >= len(sent) {
		return false
	}
	for i := range stub {
		if sent[len(sent)-len(stub)+i] != stub[i] {
			return false
		}
	}
	return true
}

func int32LCP(a, b []int32) int {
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
