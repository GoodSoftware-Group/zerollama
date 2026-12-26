package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"log/slog"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/x/mlxrunner"
)

// mlxPromptChainCache keeps stable render prefix + token IDs per agent thread.
// Gemma4 (and similar) append a generation stub at the end of every prefill
// (<|turn>model…). Turn 2 replaces that stub with the prior assistant reply,
// so full-render string prefix matching fails even when message history only
// grew append-only. We splice on the stable prefix (render minus gen stub).
const (
	mlxPromptChainMaxEntries = 16
	mlxPromptChainMaxTokens  = 2_000_000
	// The runner keep-alive is 30 minutes. The 65975-token miss was a fresh
	// tokenize five hours after the last splice, so the token IDs no longer
	// matched the KV even if that KV had been parked. A day covers that gap
	// and an overnight resume. The entry is also written to disk: restarting
	// serve to load a new binary would otherwise drop it.
	mlxPromptChainTTL = 24 * time.Hour
)

// mlxGenPromptStubs are trailing generation-prompt suffixes stripped before
// stable-prefix comparison. Longest first.
var mlxGenPromptStubs = []string{
	"<|turn>model\n<|channel>thought\n<channel|>",
	"<|turn>model\n",
	// Tool-response turns with thinking open on this channel and do not
	// write <|turn>model. Leaving it on the parked prompt puts the file
	// past the prefix the next turn replays.
	"<|channel>thought\n",
}

type mlxPromptChainEntry struct {
	stablePrefix   string
	stableTokens   []int
	msgCount       int
	msgFingerprint string
	updatedAt      time.Time
	// replayLen is the sent-token prefix before a thought the next user
	// message drops. The rest of stableTokens is the tool call a retry
	// still splices. The follow-up splices only replayLen, so a fresh
	// tokenize of the whole prompt cannot diverge inside the parked KV.
	replayLen int
}

type mlxPromptChainCache struct {
	mu          sync.Mutex
	entries     map[string]mlxPromptChainEntry
	totalTokens int
}

var globalMLXPromptChain = mlxPromptChainCache{entries: make(map[string]mlxPromptChainEntry)}

type ctxKeyPromptCacheKey struct{}

func withPromptCacheKey(ctx context.Context, key string) context.Context {
	if key == "" {
		return ctx
	}
	return context.WithValue(ctx, ctxKeyPromptCacheKey{}, key)
}

func promptCacheKeyFromCtx(ctx context.Context) string {
	k, _ := ctx.Value(ctxKeyPromptCacheKey{}).(string)
	return k
}

func mlxRenderStablePrefix(rendered string) string {
	stable, _ := mlxSplitRenderGenStub(rendered)
	// The budget sentence and the forced-tool sentence are appended to the
	// last user message for this request only. The next turn replays that
	// message without them. Storing them on the prefix makes the next
	// render fail the prefix check, the parked KV ends on text the next
	// prompt does not have, and the reload prefills the session.
	// The thought block stays in this string. A retry of the same tool
	// turn splices it. Cutting it here drops the tool call from that retry.
	// The park length stops before the block instead.
	return stripEphemeralTail(stable)
}

// stripTransientThought cuts at the closed thought block on the latest
// model turn. That block is rendered only while its assistant is still
// after the last user. The next user message drops it. A quote of the
// same tags earlier in the session stays: cutting there would throw
// away the parked prefix and the next turn would prefill the session.
func stripTransientThought(stable string) string {
	const open = "<|channel>thought\n"
	userAt := strings.LastIndex(stable, "<|turn>user\n")
	modelAt := strings.LastIndex(stable, "<|turn>model\n")
	if userAt < 0 || modelAt < userAt {
		return stable
	}
	rel := strings.Index(stable[modelAt:], open)
	if rel < 0 {
		return stable
	}
	idx := modelAt + rel
	if !strings.Contains(stable[idx+len(open):], "<channel|>") {
		return stable
	}
	return stable[:idx]
}

// stripEphemeralTail removes a one-turn paragraph that sits at the end of
// the stable text, leaving a short turn closer in place. A copy of the
// same sentence earlier in the history has a long tail after it and stays.
func stripEphemeralTail(stable string) string {
	if stable == "" {
		return stable
	}
	paras := []string{api.OutputBudgetGuidance, api.RequiredToolCallHint}
	for {
		next := stripOneEphemeral(stable, paras)
		if next == stable {
			return stable
		}
		stable = next
	}
}

func stripOneEphemeral(stable string, paras []string) string {
	for _, para := range paras {
		if para == "" {
			continue
		}
		needle := "\n\n" + para
		idx := strings.LastIndex(stable, needle)
		if idx < 0 {
			continue
		}
		rest := stable[idx+len(needle):]
		if len(rest) > 64 {
			continue
		}
		// The renderer trims the user message. The space before this
		// paragraph is trailing once the paragraph is gone, and parking
		// it leaves a token the next turn does not have. The sliding
		// window cannot rewind that one token, so the reload prefills
		// the session.
		return strings.TrimRight(stable[:idx], " \t") + rest
	}
	return stable
}

func mlxSplitRenderGenStub(rendered string) (stable, genStub string) {
	for _, stub := range mlxGenPromptStubs {
		if strings.HasSuffix(rendered, stub) {
			return rendered[:len(rendered)-len(stub)], stub
		}
	}
	return rendered, ""
}

func agentMessagesFingerprint(msgs []api.Message) string {
	if len(msgs) == 0 {
		return ""
	}
	h := sha256.New()
	for _, m := range msgs {
		_, _ = h.Write([]byte(m.Role))
		_, _ = h.Write([]byte{0})
		// The one-turn budget and tool sentences are not part of the
		// history Hermes resends. Fingerprinting them makes every next
		// turn look like an edit, the chain refuses the splice, and the
		// reload tokenizes a different sequence than the parked KV.
		// User text is trimmed by the renderer. A trailing space that
		// only existed before the one-turn sentence must not look like
		// a different message, or the splice is refused and the retry
		// tokenizes a prefix the park does not end on.
		content := chainMessageContent(m.Content)
		if m.Role == "user" {
			content = strings.TrimSpace(content)
		}
		_, _ = h.Write([]byte(content))
		_, _ = h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil)[:8])
}

func chainMessageContent(content string) string {
	content = stripEphemeralTail(content)
	for _, para := range []string{api.OutputBudgetGuidance, api.RequiredToolCallHint} {
		if content == para {
			return ""
		}
	}
	return content
}

func (c *mlxPromptChainCache) invalidate(key string) {
	// Drop stable-prefix token IDs for this thread. Called when messages_dropped > 0
	// because the cached prefix referred to messages no longer in the render.
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]mlxPromptChainEntry)
	}
	if prev, ok := c.entries[key]; ok {
		c.totalTokens -= len(prev.stableTokens)
		delete(c.entries, key)
		slog.Debug("mlx prompt chain invalidated", "key", key)
	}
	deletePromptChainFile(key)
}

func (c *mlxPromptChainCache) lookup(key string) (mlxPromptChainEntry, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]mlxPromptChainEntry)
	}
	if entry, ok := c.entries[key]; ok {
		if entry.stablePrefix != "" && len(entry.stableTokens) > 0 && !mlxPromptChainExpired(entry.updatedAt) {
			return entry, true
		}
		c.totalTokens -= len(entry.stableTokens)
		delete(c.entries, key)
	}
	// The Go process outlived the runner, but a restart (or the 15-minute
	// TTL this replaced) dropped the in-memory splice. The file is the
	// token IDs the parked KV was built from.
	entry, ok := readPromptChainFile(key)
	if !ok {
		return mlxPromptChainEntry{}, false
	}
	c.entries[key] = entry
	c.totalTokens += len(entry.stableTokens)
	return entry, true
}

func mlxPromptChainMessagesExtend(cached mlxPromptChainEntry, msgs []api.Message) bool {
	if cached.msgCount <= 0 || len(msgs) < cached.msgCount {
		return false
	}
	if len(msgs) == cached.msgCount {
		// Equal count is not append-only: verify fingerprint so in-place edits
		// (compression, last-message rewrite) do not reuse stale stable tokens.
		return agentMessagesFingerprint(msgs) == cached.msgFingerprint
	}
	return agentMessagesFingerprint(msgs[:cached.msgCount]) == cached.msgFingerprint
}

// mlxPromptChainTokensForRender reuses cached stable-prefix token IDs when agent
// history grew append-only. Tokenizes only the new stable delta + generation stub.
func mlxPromptChainTokensForRender(ctx context.Context, key, rendered string, msgs []api.Message, tokenize tokenizeFunc) ([]int, bool) {
	if key == "" || rendered == "" || tokenize == nil {
		return nil, false
	}

	entry, ok := globalMLXPromptChain.lookup(key)
	if !ok {
		return nil, false
	}
	if !mlxPromptChainMessagesExtend(entry, msgs) {
		recordMLXChainMiss(key, "messages_prefix_mismatch", map[string]any{
			"cached_msgs": entry.msgCount,
			"want_msgs":   len(msgs),
		})
		return nil, false
	}

	stable := mlxRenderStablePrefix(rendered)
	_, genStub := mlxSplitRenderGenStub(rendered)
	if len(stable) < len(entry.stablePrefix) || stable[:len(entry.stablePrefix)] != entry.stablePrefix {
		if spliced, ok := spliceBeforeThought(ctx, entry, stable, genStub, tokenize); ok {
			return spliced, true
		}
		recordMLXChainMiss(key, "stable_prefix_mismatch", map[string]any{
			"cached_stable_len": len(entry.stablePrefix),
			"stable_len":        len(stable),
		})
		return nil, false
	}

	delta := stable[len(entry.stablePrefix):]
	suffix := delta + genStub
	if suffix == "" {
		out := make([]int, len(entry.stableTokens))
		copy(out, entry.stableTokens)
		if genStub != "" {
			stubIDs, err := tokenize(ctx, genStub)
			if err != nil {
				return nil, false
			}
			out = append(out, mlxDropStandaloneBOS(entry.stableTokens, stubIDs)...)
		}
		return out, true
	}

	suffixIDs, err := tokenize(ctx, suffix)
	if err != nil {
		recordMLXChainMiss(key, "suffix_tokenize", map[string]any{"error": err.Error()})
		return nil, false
	}
	suffixIDs = mlxDropStandaloneBOS(entry.stableTokens, suffixIDs)

	out := make([]int, 0, len(entry.stableTokens)+len(suffixIDs))
	out = append(out, entry.stableTokens...)
	out = append(out, suffixIDs...)
	return out, true
}

// spliceBeforeThought replays the stored ids up to the thought the next
// user message drops, then tokenizes only the new tail. A full tokenize of
// that follow-up can merge across an earlier splice and miss the park.
func spliceBeforeThought(ctx context.Context, entry mlxPromptChainEntry, stable, genStub string, tokenize tokenizeFunc) ([]int, bool) {
	if entry.replayLen <= 0 || entry.replayLen >= len(entry.stableTokens) {
		return nil, false
	}
	head := stripTransientThought(entry.stablePrefix)
	if head == "" || head == entry.stablePrefix || !strings.HasPrefix(stable, head) {
		return nil, false
	}
	prefix := entry.stableTokens[:entry.replayLen]
	delta := stable[len(head):] + genStub
	var suffix []int
	if delta != "" {
		ids, err := tokenize(ctx, delta)
		if err != nil {
			return nil, false
		}
		suffix = mlxDropStandaloneBOS(prefix, ids)
	}
	out := make([]int, 0, len(prefix)+len(suffix))
	out = append(out, prefix...)
	out = append(out, suffix...)
	return out, true
}

// mlxDropStandaloneBOS removes the BOS that a standalone tokenize puts on a
// suffix. The stable prefix already has the prompt's one BOS. Leaving the
// second one in makes the next turn diverge at the splice, and a parked
// sliding window that ends on the previous prompt is then freed.
func mlxDropStandaloneBOS(prefix, ids []int) []int {
	if len(prefix) == 0 || len(ids) == 0 || ids[0] != prefix[0] {
		return ids
	}
	return ids[1:]
}

func mlxPromptChainReconcile(key string, spliced, fresh []int) []int {
	if len(spliced) == 0 {
		return fresh
	}
	if len(fresh) == 0 || slices.Equal(spliced, fresh) {
		return spliced
	}
	lcp := 0
	for lcp < len(spliced) && lcp < len(fresh) && spliced[lcp] == fresh[lcp] {
		lcp++
	}
	if lcp < minInt(len(spliced), len(fresh)) && len(fresh) > 256 && lcp < 64 {
		slog.Warn("mlx prompt chain splice diverged from full tokenize early; using splice for cache alignment",
			"key", key, "spliced", len(spliced), "fresh", len(fresh), "lcp", lcp)
	} else {
		slog.Debug("mlx prompt chain splice differs from full tokenize at suffix",
			"key", key, "spliced", len(spliced), "fresh", len(fresh), "lcp", lcp)
	}
	return spliced
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// stableTokensFromSent is the prefix of the token IDs that were sent to the
// model, with the generation stub removed. The parked KV was built from
// those IDs. A fresh tokenize of the stable text can merge across the stub
// boundary and no longer match that KV, so the next load cold-prefills.
func stableTokensFromSent(rendered string, sent []int, tokenize tokenizeFunc) []int {
	stable, stub := mlxSplitRenderGenStub(rendered)
	if stable == "" || len(sent) == 0 || tokenize == nil {
		return nil
	}
	if stub == "" {
		return cutEphemeralPrefix(stable, sent, tokenize)
	}
	stubIDs, err := tokenize(context.Background(), stub)
	if err != nil || len(stubIDs) == 0 || len(stubIDs) >= len(sent) {
		return nil
	}
	// Prefer the stub as encoded. Standalone Encode sometimes prepends BOS,
	// and that extra id is not in the prompt. Dropping whenever the first
	// id equals the prompt's first id also drops a real stub token when
	// those two happen to match, the suffix check fails, and the park keeps
	// the stub. The next turn then frees the sliding window.
	if !slices.Equal(sent[len(sent)-len(stubIDs):], stubIDs) {
		if len(stubIDs) < 2 || len(stubIDs)-1 >= len(sent) || !slices.Equal(sent[len(sent)-(len(stubIDs)-1):], stubIDs[1:]) {
			return nil
		}
		stubIDs = stubIDs[1:]
	}
	prefix := sent[:len(sent)-len(stubIDs)]
	return cutEphemeralPrefix(stable, prefix, tokenize)
}

// thoughtParkCut is the sent-token length before a closed thought block.
// That block is rendered only while its assistant is the latest turn. The
// next user message drops it, so a park that includes it is not a prefix
// of the follow-up and the session prefills from the start. The chain
// still stores the block: a retry of this same turn has to splice the
// tool call that follows it.
func thoughtParkCut(rendered string, sent []int, tokenize tokenizeFunc) int {
	raw, _ := mlxSplitRenderGenStub(rendered)
	cut := stripEphemeralTail(stripTransientThought(raw))
	if cut == "" || cut == stripEphemeralTail(raw) || tokenize == nil || len(sent) < 2 {
		return 0
	}
	replayed, err := tokenize(context.Background(), cut)
	if err != nil || len(replayed) == 0 {
		return 0
	}
	if len(replayed) > 1 && replayed[0] != sent[0] && replayed[1] == sent[0] {
		replayed = replayed[1:]
	}
	n := 0
	for n < len(sent) && n < len(replayed) && sent[n] == replayed[n] {
		n++
	}
	if n == 0 || n >= len(sent) {
		return 0
	}
	return n
}

// cutEphemeralPrefix drops the one-turn paragraph from the sent-token
// prefix. The paragraph is in this request and not in the next one. Parking
// it leaves the sliding window past the tokens the next load replays.
func cutEphemeralPrefix(stable string, prefix []int, tokenize tokenizeFunc) []int {
	stripped := stripEphemeralTail(stable)
	if stripped == stable || len(prefix) == 0 || tokenize == nil {
		return append([]int(nil), prefix...)
	}
	replayed, err := tokenize(context.Background(), stripped)
	if err != nil || len(replayed) == 0 {
		// The sentence is the tail of these ids. Keeping them parks past
		// the text the next load replays.
		return dropEphemeralTail(prefix)
	}
	if len(replayed) > 1 && replayed[0] != prefix[0] && replayed[1] == prefix[0] {
		replayed = replayed[1:]
	}
	n := 0
	for n < len(prefix) && n < len(replayed) && prefix[n] == replayed[n] {
		n++
	}
	// A tokenize that stops early did not find the sentence. Keeping the
	// tail parks it. The reload restores that offset, the sliding window
	// cannot rewind, and the session prefills from the start.
	if n == 0 || len(prefix)-n > mlxPromptStableTail {
		return dropEphemeralTail(prefix)
	}
	return append([]int(nil), prefix[:n]...)
}

// ephemeralUnalignedTail covers both one-turn paragraphs and the turn
// closer when their token boundary is unknown. Stopping this far short of
// the sent ids is a few hundred tokens of prefill. Stopping after the
// sentence is a full reload of the session.
const ephemeralUnalignedTail = 128

func dropEphemeralTail(prefix []int) []int {
	if len(prefix) == 0 {
		return nil
	}
	drop := ephemeralUnalignedTail
	if drop >= len(prefix) {
		drop = len(prefix) / 2
	}
	if drop <= 0 {
		return append([]int(nil), prefix...)
	}
	return append([]int(nil), prefix[:len(prefix)-drop]...)
}

// mlxPromptStableTail is how far the replayed prefix may stop short of the
// sent prompt and still be the generation stub. A longer tail is a new
// message. When that tail is still the minority of the prompt, the shared
// prefix is what the next turn replays.
const mlxPromptStableTail = 512

// mlxPromptStableLen is the sent-token prefix the next turn still starts
// with. The chain replays that prefix and replaces the tail. Zero keeps the
// whole prompt: the stub was not a suffix, the overlap is the entire
// prompt, or the tokenize diverged before half of it.
func mlxPromptStableLen(m *Model, key, rendered string, sent []int, tokenize tokenizeFunc, detok detokenizeFunc) int {
	if m == nil || !m.IsMLX() || len(sent) < 2 {
		return 0
	}
	ids := stableTokensFromSent(rendered, sent, tokenize)
	if len(ids) == 0 {
		stable := mlxRenderStablePrefix(rendered)
		if stable != "" && tokenize != nil {
			var err error
			ids, err = tokenize(context.Background(), stable)
			if err != nil || len(ids) == 0 {
				ids = nil
			}
		}
	}
	n := promptStableBoundary(sent, ids)
	if n <= 0 {
		// Zero parks the whole prompt, sentence included. The next load
		// restores past the text that turn replays and prefills the session.
		raw, _ := mlxSplitRenderGenStub(rendered)
		if stripEphemeralTail(raw) != raw {
			cut := dropEphemeralTail(sent)
			if len(cut) > 0 && len(cut) < len(sent) {
				n = len(cut)
			}
		}
	}
	stable := mlxRenderStablePrefix(rendered)
	// The unaligned cut is not what the next splice replays. Parking past
	// the stored ids restores a window the next turn does not send, and
	// the reload prefills the session.
	if entry, ok := chainEntryPrefix(key, stable, sent); ok && (n <= 0 || len(sent)-n >= ephemeralUnalignedTail) {
		if _, ext := extendChainPrefix(key, stable, sent, tokenize, detok); len(ext) > len(entry.stableTokens) {
			n = len(ext)
		} else {
			n = len(entry.stableTokens)
		}
	} else if n <= 0 {
		// The render missed the stored text, so this turn will not splice.
		// The sent ids can still start with the chain. Parking the whole
		// prompt restores past those ids, the next turn does not send that
		// tail, and the sliding window prefills the session.
		if entry, ok := chainBySentPrefix(key, sent); ok {
			n = len(entry.stableTokens)
		}
	}
	// A short tail is the generation stub, so the boundary above keeps n.
	// The next splice still sends the stored chain, not this turn's fresh
	// tokenize. Parking past the chain restores tokens the splice does not
	// send, the sliding window cannot rewind, and the session prefills.
	if n > 0 {
		if entry, ok := chainBySentPrefix(key, sent); ok && len(entry.stableTokens) < n {
			n = len(entry.stableTokens)
		}
	}
	// The thought was dropped. This turn's ids start with the prefix the
	// next splice sends, and the rest of the stored chain is the thought.
	// Parking past that prefix restores tokens the splice does not send.
	if n > 0 {
		if entry, ok := chainReplayPrefix(key, sent); ok && entry.replayLen < n {
			n = entry.replayLen
		}
	}
	return parkLenBeforeThought(rendered, sent, tokenize, n)
}

// parkLenBeforeThought stops the file before a thought the next user
// message drops. A chain that still holds the tool call can be longer;
// the park must not be, or the follow-up prefills the session.
func parkLenBeforeThought(rendered string, sent []int, tokenize tokenizeFunc, n int) int {
	cut := thoughtParkCut(rendered, sent, tokenize)
	if cut > 0 && (n <= 0 || cut < n) {
		return cut
	}
	return n
}

// chainEntryPrefix is the stored token prefix this turn still starts with.
// A fresh tokenize that diverges must not throw it away: the parked KV was
// built from these ids, and the next turn splices them.
func chainEntryPrefix(key, stable string, sent []int) (mlxPromptChainEntry, bool) {
	if key == "" || stable == "" || len(sent) == 0 {
		return mlxPromptChainEntry{}, false
	}
	entry, ok := globalMLXPromptChain.lookup(key)
	if !ok || len(entry.stableTokens) == 0 || len(entry.stableTokens) >= len(sent) {
		return mlxPromptChainEntry{}, false
	}
	if entry.stablePrefix == "" || !strings.HasPrefix(stable, entry.stablePrefix) {
		return mlxPromptChainEntry{}, false
	}
	if !slices.Equal(sent[:len(entry.stableTokens)], entry.stableTokens) {
		return mlxPromptChainEntry{}, false
	}
	return entry, true
}

// extendChainPrefix appends the longest prefix of the new stable tail whose
// tokens sit immediately after the stored prefix in this turn's sent ids.
// The stored text is only the part those tokens cover. Storing the rest of
// the tail would make the next splice drop it. The park stops on this cut,
// and both the retry and the next turn start from it.
func extendChainPrefix(key, stable string, sent []int, tokenize tokenizeFunc, detok detokenizeFunc) (string, []int) {
	entry, ok := chainEntryPrefix(key, stable, sent)
	if !ok || tokenize == nil {
		return "", nil
	}
	delta := stable[len(entry.stablePrefix):]
	if delta == "" {
		return "", nil
	}
	deltaIDs, err := tokenize(context.Background(), delta)
	if err != nil || len(deltaIDs) == 0 {
		return "", nil
	}
	deltaIDs = mlxDropStandaloneBOS(entry.stableTokens, deltaIDs)
	tail := sent[len(entry.stableTokens):]
	n := 0
	for n < len(deltaIDs) && n < len(tail) && deltaIDs[n] == tail[n] {
		n++
	}
	if n == 0 {
		return "", nil
	}
	// The stub is still in sent. A cut that consumes it is the generation
	// prompt, and the next turn does not replay those tokens.
	if len(entry.stableTokens)+n >= len(sent) {
		n--
	}
	if n <= 0 {
		return "", nil
	}
	ids := make([]int, 0, len(entry.stableTokens)+n)
	ids = append(ids, entry.stableTokens...)
	ids = append(ids, deltaIDs[:n]...)
	if n == len(deltaIDs) {
		return entry.stablePrefix + delta, ids
	}
	// The tail diverges where the one-turn sentence was tokenized in
	// context. Decode the matching ids and keep that text only when it
	// round-trips, so the next splice starts where the park stops.
	if detok == nil {
		return "", nil
	}
	text, err := detok(context.Background(), ids)
	if err != nil || text == "" || !strings.HasPrefix(stable, text) || !strings.HasPrefix(text, entry.stablePrefix) || text == entry.stablePrefix {
		return "", nil
	}
	replayed, err := tokenize(context.Background(), text)
	if err != nil || !tokenIDsMatch(ids, replayed) {
		return "", nil
	}
	return text, ids
}

// tokenIDsMatch reports whether got is ids, or ids with the standalone
// BOS the tokenizer prepends. Dropping whenever the first ids match would
// also drop a real first token.
func tokenIDsMatch(ids, got []int) bool {
	if slices.Equal(got, ids) {
		return true
	}
	return len(got) == len(ids)+1 && len(ids) > 0 && got[0] == ids[0] && slices.Equal(got[1:], ids)
}

// promptStableBoundary is the longest shared prefix of the sent ids and the
// ids the next turn will replay. Zero means park the whole prompt. A short
// tail is the generation stub. A long shared prefix with a longer tail is
// still the next turn's start; parking past it frees the sliding window.
func promptStableBoundary(sent, replayed []int) int {
	n := 0
	limit := len(sent)
	if len(replayed) < limit {
		limit = len(replayed)
	}
	for n < limit && sent[n] == replayed[n] {
		n++
	}
	if n <= 0 || n >= len(sent) {
		return 0
	}
	// A short tail is the generation stub. A shared prefix that is at least
	// half this prompt is still the next turn's start: parking past it
	// frees the sliding window. A shorter overlap stays in the file so a
	// retry that resends these token IDs still hits. Rewinding a finished
	// prefill down to a few thousand tokens is not worth that miss.
	if len(sent)-n <= mlxPromptStableTail || n*2 >= len(sent) {
		return n
	}
	return 0
}

func rememberMLXPromptChain(m *Model, opts map[string]any, rendered string, msgs []api.Message, sent []int, tokenize tokenizeFunc, detok detokenizeFunc) {
	if m == nil || !m.IsMLX() || tokenize == nil {
		return
	}
	key := modality.ExtractPromptCacheKey(opts)
	if key == "" || rendered == "" || len(msgs) == 0 {
		return
	}
	stable := mlxRenderStablePrefix(rendered)
	if stable == "" {
		return
	}
	stableIDs := stableTokensFromSent(rendered, sent, tokenize)
	replay := thoughtParkCut(rendered, sent, tokenize)
	store := func(prefix string, ids []int) {
		cut := 0
		if replay > 0 && replay < len(ids) && replay <= len(sent) && slices.Equal(ids[:replay], sent[:replay]) {
			cut = replay
		}
		globalMLXPromptChain.rememberCut(key, prefix, ids, msgs, cut)
	}
	// A precise cut is the prefix the next splice replays.
	if len(stableIDs) > 0 && len(sent)-len(stableIDs) < ephemeralUnalignedTail {
		store(stable, stableIDs)
		return
	}
	// The stub was not a suffix of the sent ids. A fresh tokenize of the
	// stable text can still be that prefix. The park uses this cut. Leaving
	// the chain on an older prefix makes the next splice retokenize it and
	// miss the file. A partial match is not stored: the splice would treat
	// the whole stable string as those few tokens and drop the rest.
	if len(stableIDs) == 0 && tokenize != nil {
		if ids, err := tokenize(context.Background(), stable); err == nil && len(ids) > 0 {
			if len(ids) > 1 && len(sent) > 0 && ids[0] != sent[0] && ids[1] == sent[0] {
				ids = ids[1:]
			}
			n := promptStableBoundary(sent, ids)
			if n > 0 && n == len(ids) {
				if prev, ok := chainBySentPrefix(key, sent); !ok || len(prev.stableTokens) < n {
					store(stable, append([]int(nil), sent[:n]...))
					return
				}
			}
		}
	}
	// The stub was not a suffix, or the sentence could not be aligned.
	// Remembering the short ids makes the next splice drop the tail of
	// the history. This turn's sent ids can still start with the chain
	// from the previous splice. Deleting that chain makes the next turn
	// tokenize the history and miss the parked prefix.
	if prefix, ids := extendChainPrefix(key, stable, sent, tokenize, detok); len(ids) > 0 {
		store(prefix, ids)
		return
	}
	if _, ok := chainEntryPrefix(key, stable, sent); ok {
		return
	}
	// The render of this turn is not a byte prefix of the stored text, which
	// is what the splice checks. The sent ids can still start with the
	// stored ids: the live KV was built from them, and a later turn whose
	// render does start with that text splices them. Deleting the chain
	// here makes that turn tokenize from scratch and miss the park.
	if chainTokensArePrefix(key, sent) {
		return
	}
	// This turn starts with the parked cut and not with the thought that
	// follows it in the chain. The chain becomes that cut. The park writes
	// the same tokens, and the next splice sends them.
	if entry, ok := chainReplayPrefix(key, sent); ok {
		head := stripTransientThought(entry.stablePrefix)
		if head != "" && head != entry.stablePrefix && strings.HasPrefix(stable, head) {
			globalMLXPromptChain.rememberCut(key, head, append([]int(nil), sent[:entry.replayLen]...), msgs, 0)
		}
		return
	}
	globalMLXPromptChain.invalidate(key)
}

// chainReplayPrefix is the stored cut before a thought the next user
// message drops. The sent ids start with that cut and not with the rest
// of the chain, which still holds the thought for a retry.
func chainReplayPrefix(key string, sent []int) (mlxPromptChainEntry, bool) {
	if key == "" || len(sent) == 0 {
		return mlxPromptChainEntry{}, false
	}
	entry, ok := globalMLXPromptChain.lookup(key)
	if !ok || entry.replayLen <= 0 || entry.replayLen > len(sent) || entry.replayLen >= len(entry.stableTokens) {
		return mlxPromptChainEntry{}, false
	}
	if !slices.Equal(sent[:entry.replayLen], entry.stableTokens[:entry.replayLen]) {
		return mlxPromptChainEntry{}, false
	}
	if len(entry.stableTokens) < len(sent) && slices.Equal(sent[:len(entry.stableTokens)], entry.stableTokens) {
		return mlxPromptChainEntry{}, false
	}
	return entry, true
}

// chainTokensArePrefix reports whether this turn's sent ids still start
// with the stored chain. The stable text can fail the byte check while
// those ids remain the prefix the parked KV was built from.
func chainTokensArePrefix(key string, sent []int) bool {
	_, ok := chainBySentPrefix(key, sent)
	return ok
}

// chainBySentPrefix is the stored chain when this turn's sent ids still
// start with it. The stable text may not, which is what the splice checks.
func chainBySentPrefix(key string, sent []int) (mlxPromptChainEntry, bool) {
	if key == "" || len(sent) == 0 {
		return mlxPromptChainEntry{}, false
	}
	entry, ok := globalMLXPromptChain.lookup(key)
	if !ok || len(entry.stableTokens) == 0 || len(entry.stableTokens) >= len(sent) {
		return mlxPromptChainEntry{}, false
	}
	if !slices.Equal(sent[:len(entry.stableTokens)], entry.stableTokens) {
		return mlxPromptChainEntry{}, false
	}
	return entry, true
}

func (c *mlxPromptChainCache) remember(key, stablePrefix string, stableTokens []int, msgs []api.Message) {
	c.rememberCut(key, stablePrefix, stableTokens, msgs, 0)
}

func (c *mlxPromptChainCache) rememberCut(key, stablePrefix string, stableTokens []int, msgs []api.Message, replayLen int) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.entries == nil {
		c.entries = make(map[string]mlxPromptChainEntry)
	}

	if prev, ok := c.entries[key]; ok {
		c.totalTokens -= len(prev.stableTokens)
		delete(c.entries, key)
	}

	stored := make([]int, len(stableTokens))
	copy(stored, stableTokens)
	c.entries[key] = mlxPromptChainEntry{
		stablePrefix:   stablePrefix,
		stableTokens:   stored,
		msgCount:       len(msgs),
		msgFingerprint: agentMessagesFingerprint(msgs),
		updatedAt:      time.Now().UTC(),
		replayLen:      replayLen,
	}
	c.totalTokens += len(stored)
	if err := writePromptChainFile(key, c.entries[key]); err != nil {
		slog.Warn("mlx prompt chain save failed", "key", key, "error", err)
	}
	c.evictLocked()
}

func (c *mlxPromptChainCache) evictLocked() {
	for len(c.entries) > mlxPromptChainMaxEntries || c.totalTokens > mlxPromptChainMaxTokens {
		var oldestKey string
		var oldestTime time.Time
		first := true
		for k, e := range c.entries {
			if first || e.updatedAt.Before(oldestTime) {
				oldestKey = k
				oldestTime = e.updatedAt
				first = false
			}
		}
		if oldestKey == "" {
			break
		}
		if prev, ok := c.entries[oldestKey]; ok {
			c.totalTokens -= len(prev.stableTokens)
			delete(c.entries, oldestKey)
			// The park file is the KV. This entry is the token IDs that KV
			// was built from. Deleting the file because a newer thread filled
			// the memory cap makes the next turn of this session tokenize
			// again, and that sequence misses the parked prefix.
			if mlxrunner.ParkKeepsSession(oldestKey, prev.stableTokens) {
				slog.Debug("mlx prompt chain evicted from memory; park keeps the file", "key", oldestKey)
			} else {
				deletePromptChainFile(oldestKey)
				slog.Debug("mlx prompt chain evicted", "key", oldestKey)
			}
		}
	}
}

func mlxPromptChainExpired(updated time.Time) bool {
	return mlxPromptChainTTL > 0 && time.Since(updated) > mlxPromptChainTTL
}

func mlxPromptChainDir() string {
	if dir := strings.TrimSpace(os.Getenv("ZEROLLAMA_MLX_PROMPT_CHAIN_DIR")); dir != "" {
		return dir
	}
	return filepath.Join(filepath.Dir(envconfig.Models()), "mlx-prompt-chain")
}

func promptChainPath(key string) string {
	sum := sha256.Sum256([]byte(key))
	return filepath.Join(mlxPromptChainDir(), hex.EncodeToString(sum[:8])+".json")
}

type promptChainDisk struct {
	StablePrefix   string    `json:"stable_prefix"`
	StableTokens   []int     `json:"stable_tokens"`
	MsgCount       int       `json:"msg_count"`
	MsgFingerprint string    `json:"msg_fingerprint"`
	UpdatedAt      time.Time `json:"updated_at"`
	ReplayLen      int       `json:"replay_len,omitempty"`
}

func writePromptChainFile(key string, entry mlxPromptChainEntry) error {
	if strings.TrimSpace(key) == "" || entry.stablePrefix == "" || len(entry.stableTokens) == 0 {
		return nil
	}
	dir := mlxPromptChainDir()
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	body, err := json.Marshal(promptChainDisk{
		StablePrefix:   entry.stablePrefix,
		StableTokens:   entry.stableTokens,
		MsgCount:       entry.msgCount,
		MsgFingerprint: entry.msgFingerprint,
		UpdatedAt:      entry.updatedAt.UTC(),
		ReplayLen:      entry.replayLen,
	})
	if err != nil {
		return err
	}
	path := promptChainPath(key)
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, body, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func readPromptChainFile(key string) (mlxPromptChainEntry, bool) {
	body, err := os.ReadFile(promptChainPath(key))
	if err != nil {
		return mlxPromptChainEntry{}, false
	}
	var disk promptChainDisk
	if err := json.Unmarshal(body, &disk); err != nil || disk.StablePrefix == "" || len(disk.StableTokens) == 0 {
		deletePromptChainFile(key)
		return mlxPromptChainEntry{}, false
	}
	if mlxPromptChainExpired(disk.UpdatedAt) {
		// Keep-alive refreshes the park after the last splice. A chain
		// that expires in that gap is deleted, the next turn tokenizes
		// the prompt, and those IDs are not the ones in the file. The
		// load then prefills the whole session.
		if mlxrunner.ParkKeepsSession(key, disk.StableTokens) {
			disk.UpdatedAt = time.Now().UTC()
			entry := mlxPromptChainEntry{
				stablePrefix:   disk.StablePrefix,
				stableTokens:   append([]int(nil), disk.StableTokens...),
				msgCount:       disk.MsgCount,
				msgFingerprint: disk.MsgFingerprint,
				updatedAt:      disk.UpdatedAt,
				replayLen:      disk.ReplayLen,
			}
			if err := writePromptChainFile(key, entry); err != nil {
				slog.Warn("mlx prompt chain refresh failed", "key", key, "error", err)
			}
			return entry, true
		}
		deletePromptChainFile(key)
		// A silent drop is what the 14:29 reload looked like: no splice and
		// no miss, then a full tokenize that did not match the parked IDs.
		recordMLXChainMiss(key, "expired", map[string]any{
			"age_ms": time.Since(disk.UpdatedAt).Milliseconds(),
		})
		return mlxPromptChainEntry{}, false
	}
	return mlxPromptChainEntry{
		stablePrefix:   disk.StablePrefix,
		stableTokens:   append([]int(nil), disk.StableTokens...),
		msgCount:       disk.MsgCount,
		msgFingerprint: disk.MsgFingerprint,
		updatedAt:      disk.UpdatedAt,
		replayLen:      disk.ReplayLen,
	}, true
}

func deletePromptChainFile(key string) {
	os.Remove(promptChainPath(key))
}

func recordMLXChainMiss(key, reason string, extra map[string]any) {
	slog.Debug("mlx prompt chain miss", "key", key, "reason", reason)
	fields := map[string]any{
		"prompt_cache_key": key,
		"reason":           reason,
	}
	for k, v := range extra {
		fields[k] = v
	}
	RecordAgentStatsEvent("prompt_chain_miss", fields)
}
