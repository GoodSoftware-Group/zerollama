package mlxrunner

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"syscall"
	"time"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

const (
	mlxKVParkVersion = 1
	// mlxKVParkTTL is how long a park file stays valid after the runner
	// exits. Keep-alive drops the process after 30 minutes, but the chat
	// comes back later: the 65975-token miss was about four hours after
	// that process died. A file that expires with the process is already
	// gone, and the load cold-prefills the session. A day covers that gap
	// and an overnight resume. One file per model.
	mlxKVParkTTL = 24 * time.Hour
	// mlxKVParkMaxBytes refuses a dump that would copy more than this much
	// live KV. Past that, the unload proceeds and the next load prefills.
	mlxKVParkMaxBytes = 24 << 30
	// mlxKVParkReserveBytes stays free on the park volume. gemma4 26b-optiq
	// full-attention KV is 2 heads (no v_proj) at head 512, not 8. A 4-bit
	// park of the 65975-token prefix is about 419 MiB, so it fits this
	// volume. 3-bit then 2-bit are the fallback when a write still comes
	// back full. The file is skipped only when none of those fit.
	mlxKVParkReserveBytes   = 256 << 20
	mlxKVParkFallbackBudget = 2 << 30
	mlxKVParkQuantBits      = 4
	mlxKVParkQuantGroup     = 64
	// mlxKVParkRewriteGap is how far the live prefix may grow past the file
	// before the next park rewrites it. A kill in between re-prefills that
	// gap, not the whole session.
	mlxKVParkRewriteGap = 4096
	// mlxKVParkForeignSlack is how far a different session's file may sit
	// past this turn and still be replaced. Gemma's generation stub is 7
	// tokens. A file that ends inside that stub is not a longer
	// conversation; keeping it skips this write, the next load restores
	// the stub under the other key, and this chat cold-prefills.
	mlxKVParkForeignSlack = 8
	// KVParkWait is how long an unload waits for the park file to hit disk.
	// Quantizing a ~65k gemma prefix and writing it on a full volume can
	// outlast a few minutes; killing the runner early drops the file.
	KVParkWait = 12 * time.Minute
)

// kvParkResult is the runner's reply to POST /v1/cache/park.
type kvParkResult struct {
	Parked bool   `json:"parked"`
	Offset int    `json:"offset,omitempty"`
	Tokens int    `json:"tokens,omitempty"`
	Bytes  int    `json:"bytes,omitempty"`
	Reason string `json:"reason,omitempty"`
}

type kvParkFile struct {
	Version        int           `json:"version"`
	Model          string        `json:"model"`
	PromptCacheKey string        `json:"prompt_cache_key"`
	Tokens         []int32       `json:"tokens"`
	Offset         int           `json:"offset"`
	Created        time.Time     `json:"created"`
	Layers         []kvParkLayer `json:"layers"`
}

type kvParkLayer struct {
	Kind    string `json:"kind"`
	Offset  int    `json:"offset"`
	Idx     int    `json:"idx,omitempty"`
	Keys    string `json:"keys,omitempty"`
	Values  string `json:"values,omitempty"`
	Conv    string `json:"conv,omitempty"`
	Delta   string `json:"delta,omitempty"`
	Bits    int    `json:"bits,omitempty"`
	Group   int    `json:"group,omitempty"`
	Elem    int    `json:"elem,omitempty"`
	KScales string `json:"k_scales,omitempty"`
	KBiases string `json:"k_biases,omitempty"`
	VScales string `json:"v_scales,omitempty"`
	VBiases string `json:"v_biases,omitempty"`
}

func mlxKVParkEnabled() bool {
	switch strings.ToLower(strings.TrimSpace(os.Getenv("ZEROLLAMA_MLX_KV_PARK"))) {
	case "0", "false", "off", "no":
		return false
	default:
		return true
	}
}

// mlxKVParkRoot is where park files live. macOS gives each login its own
// TMPDIR under /var/folders. The runner inherits that from whichever shell
// started serve. A later serve from launchd or another terminal has a
// different temp directory, does not see the file, and cold-prefills the
// session. The file sits beside the models so both processes find it.
func mlxKVParkRoot() string {
	if dir := strings.TrimSpace(os.Getenv("ZEROLLAMA_MLX_KV_PARK_DIR")); dir != "" {
		return dir
	}
	return filepath.Join(filepath.Dir(envconfig.Models()), "mlx-kv")
}

func mlxKVParkDir(model string) string {
	sum := sha256.Sum256([]byte(model))
	return filepath.Join(mlxKVParkRoot(), hex.EncodeToString(sum[:8]))
}

// parkTokenSpan keeps the prompt prefix the live KV still covers, plus
// draftLookahead tokens so trie keys pack each slot with the token after it.
// A resume past the saved prompt cannot fast-path on the next turn, because
// that turn's longest common prefix stops at the prompt.
func parkTokenSpan(inputs []int32, offset, lookahead int) ([]int32, bool) {
	if offset <= 0 || lookahead < 0 {
		return nil, false
	}
	n := offset + lookahead
	if n > len(inputs) {
		return nil, false
	}
	return inputs[:n], true
}

// parkRewindNeedsSnapshots is true when any live layer cannot Restore(nil)
// back to an earlier offset. Rotating rings and recurrent state are in that
// set; dense KV can drop a tail in place.
func (c *kvCache) parkRewindNeedsSnapshots() bool {
	if c == nil {
		return false
	}
	for _, kv := range c.caches {
		switch kv.(type) {
		case *cache.RotatingKVCache, *cache.RecurrentCache:
			return true
		}
	}
	return false
}

// parkMaxOffset is the deepest prefix this session may publish. The
// generation stub is the tail of the prompt. The next turn's tokens start
// at promptStableLen, and a restored sliding window that continues past
// that point is freed on the mismatch.
func (c *kvCache) parkMaxOffset(lookahead int) int {
	if c == nil {
		return 0
	}
	maxOff := len(c.lastSessionInputs) - lookahead
	if c.promptStableLen > 0 && c.promptStableLen < maxOff {
		maxOff = c.promptStableLen
	}
	return maxOff
}

// mlxRunnerGenStubs are the generation prompts a rendered turn appends.
// The server normally sends PromptStableLen so the park stops before them.
// When that length is missing, a file that includes the stub is not a prefix
// of the next turn, and the reload cold-prefills the session.
var mlxRunnerGenStubs = []string{
	"<|turn>model\n<|channel>thought\n<channel|>",
	"<|turn>model\n",
	"<|channel>thought\n",
}

// sessionParkMax is the deepest prefix this process may publish. A server
// stable length wins. Otherwise a known generation stub at the end of the
// sent tokens is not published: the next turn does not replay it.
func (r *Runner) sessionParkMax(lookahead int) int {
	if r == nil {
		return 0
	}
	maxOff := r.cache.parkMaxOffset(lookahead)
	if r.cache.promptStableLen > 0 || maxOff <= 0 {
		return maxOff
	}
	trimmed := trimGenStubOffset(r.cache.lastSessionInputs, r.cachedGenStubTails())
	if trimmed > 0 && trimmed < maxOff {
		return trimmed
	}
	return maxOff
}

func (r *Runner) cachedGenStubTails() [][]int32 {
	if r == nil {
		return nil
	}
	if r.genStubTails != nil {
		return r.genStubTails
	}
	if r.Tokenizer == nil {
		return nil
	}
	var tails [][]int32
	for _, stub := range mlxRunnerGenStubs {
		ids := r.Tokenizer.Encode(stub, r.Tokenizer.AddBOS())
		if len(ids) == 0 {
			continue
		}
		tails = append(tails, append([]int32(nil), ids...))
	}
	if tails == nil {
		tails = [][]int32{}
	}
	r.genStubTails = tails
	return tails
}

// stableLenForPark is the prefix the next turn still starts with. The length
// the server sent wins. When it is missing, a generation stub at the end of
// the sent tokens is the boundary: a snapshot and the park file have to stop
// there, or the only restore point sits on the stub and the next load
// cold-prefills the session.
func stableLenForPark(requested int, tokens []int32, tails [][]int32) int {
	if requested > 0 && requested < len(tokens) {
		return requested
	}
	trimmed := trimGenStubOffset(tokens, tails)
	if trimmed > 0 && trimmed < len(tokens) {
		return trimmed
	}
	return 0
}

// trimGenStubOffset is the sent-token index where a known generation stub
// begins. Zero means the tokens do not end in one of those stubs. A leading
// id that standalone Encode prepended is dropped only when the remainder is
// the suffix; dropping it whenever it matches the prompt's first token also
// drops a real stub token.
func trimGenStubOffset(tokens []int32, tails [][]int32) int {
	if len(tokens) < 2 || len(tails) == 0 {
		return 0
	}
	best := 0
	for _, stub := range tails {
		n := genStubSuffixLen(tokens, stub)
		if n > best {
			best = n
		}
	}
	if best == 0 || best >= len(tokens) || best > 512 {
		return 0
	}
	return len(tokens) - best
}

func genStubSuffixLen(tokens, stub []int32) int {
	if len(stub) == 0 || len(stub) >= len(tokens) {
		return 0
	}
	if hasInt32Suffix(tokens, stub) {
		return len(stub)
	}
	if len(stub) >= 2 && hasInt32Suffix(tokens, stub[1:]) {
		return len(stub) - 1
	}
	return 0
}

func hasInt32Suffix(tokens, suffix []int32) bool {
	if len(suffix) == 0 || len(suffix) > len(tokens) {
		return false
	}
	return slices.Equal(tokens[len(tokens)-len(suffix):], suffix)
}

func (r *Runner) parkKV() (kvParkResult, error) {
	if r == nil || r.Model == nil || !mlxKVParkEnabled() {
		return kvParkResult{Reason: "disabled"}, nil
	}
	c := &r.cache
	if c.unkeyedRequest {
		return kvParkResult{Reason: "unkeyed request"}, nil
	}
	if len(c.caches) == 0 || len(c.lastSessionInputs) == 0 || strings.TrimSpace(c.lastPromptCacheKey) == "" {
		return kvParkResult{Reason: "no session"}, nil
	}

	lookahead := c.draftLookahead
	if lookahead < 0 {
		lookahead = 0
	}
	// Cache offsets index trie keys. With draft look-ahead L, key(tokens)
	// has len(tokens)-L entries, so the deepest prefix we can name is
	// len(prompt)-L. The generation stub sits at the end of that prompt.
	// The next turn replaces it, and the restored window cannot rewind
	// those few tokens, so the cap is the stable prefix.
	maxOff := r.sessionParkMax(lookahead)
	if maxOff <= 0 {
		return kvParkResult{Reason: "prompt shorter than look-ahead"}, nil
	}
	var off int
	var rewindPath []*trieNode
	if c.parkRewindNeedsSnapshots() {
		live := c.minCacheOffset()
		// A cancelled prefill sits on a prefix of this prompt. An earlier
		// trie snapshot is a valid rewind, and using it discarded the
		// tokens past that snapshot. The retry prefilled them again and
		// the client gave up. The live layers already agree, so the file
		// starts there. Past the stable prefix the snapshot is still the
		// rewind: that tail is the generation stub.
		if live > 0 && live <= maxOff && c.maxCacheOffset() == live {
			off = live
		} else {
			path, resume, ok := bestRestorableOffset(c.activePath, maxOff)
			if ok && resume > 0 {
				off = resume
				rewindPath = path
			} else {
				return kvParkResult{Reason: "no restorable offset"}, nil
			}
		}
	} else {
		off = maxOff
		if c.minCacheOffset() < off {
			return kvParkResult{Reason: "cache shorter than prompt"}, nil
		}
	}
	// Skip before rewind. A file that already names this prefix must not
	// make an idle turn throw the live window away. A longer file for this
	// prompt, or for another session on the same model, must not be replaced
	// by a prefix this turn has not reached yet.
	if meta, err := readKVParkMeta(r.modelName); err == nil {
		if parkFileCovers(meta, c.lastPromptCacheKey, c.lastSessionInputs, off) {
			// The tensors already match. Reset the TTL instead of rewriting
			// a multi-gigabyte file on every idle unload.
			if err := touchKVPark(r.modelName, meta); err != nil {
				slog.Warn("mlx kv park refresh failed", "error", err)
			}
			// The file can sit a chunk behind off. The live cache cannot
			// sit past the stable prefix: the next turn does not replay
			// the generation stub, and a resident window that still
			// holds it is freed.
			r.rewindLivePastStable(c, off, rewindPath, maxOff)
			return kvParkResult{Reason: "already parked"}, nil
		}
		// maxOff is sessionParkMax. The server often sends PromptStableLen 0
		// and the runner trims the generation stub itself. Passing
		// promptStableLen here keeps a file that ends inside that stub.
		// The next load restores the stub, cannot rewind it, and cold-prefills.
		if parkFileKeepsLonger(meta, c.lastPromptCacheKey, c.lastSessionInputs, off, maxOff) {
			if strings.TrimSpace(meta.PromptCacheKey) == strings.TrimSpace(c.lastPromptCacheKey) {
				if err := touchKVPark(r.modelName, meta); err != nil {
					slog.Warn("mlx kv park refresh failed", "error", err)
				}
			}
			slog.Info("mlx kv park kept longer prefix",
				"model", r.modelName,
				"kept_offset", meta.Offset,
				"live_offset", off,
				"kept_key", meta.PromptCacheKey,
			)
			r.rewindLivePastStable(c, off, rewindPath, maxOff)
			return kvParkResult{Reason: "longer prefix parked"}, nil
		}
	}
	if c.minCacheOffset() != off || c.maxCacheOffset() != off {
		if c.parkRewindNeedsSnapshots() {
			if !c.rewindCachesKeepingLive(rewindPath, off) {
				// A miss before any layer moved leaves the live prefix in
				// place; write that. A miss after a partial move frees every
				// layer (offset 0) so this does not publish a split window.
				// An earlier checkpoint file is what the next load resumes.
				if live := c.minCacheOffset(); live > 0 && live <= maxOff && c.maxCacheOffset() == live && live != off {
					off = live
				} else {
					return kvParkResult{Reason: "rewind failed"}, nil
				}
			}
		} else if !c.rewindCachesTo(off) {
			return kvParkResult{Reason: "rewind failed"}, nil
		}
	}
	if c.minCacheOffset() != off || c.maxCacheOffset() != off {
		return kvParkResult{Reason: "layers disagree"}, nil
	}
	return r.writeParkAt(c, off, lookahead, true)
}

// rewindLivePastStable pulls a resident window back to off when it has
// already run into the generation stub. A checkpoint that is still a
// prefix of off stays on disk. Rewriting it would quantize the session
// again, and either copy resumes the next load. The live cache is the
// one the same process will extend, so it has to stop on that prefix.
func (r *Runner) rewindLivePastStable(c *kvCache, off int, path []*trieNode, maxOff int) {
	if r == nil || c == nil || off <= 0 || maxOff <= 0 {
		return
	}
	if c.minCacheOffset() <= maxOff && c.maxCacheOffset() <= maxOff {
		return
	}
	if c.parkRewindNeedsSnapshots() {
		_ = c.rewindCachesKeepingLive(path, off)
		return
	}
	_ = c.rewindCachesTo(off)
}

// mlxKVParkCheckpointGap is how far a prefill may run past the file before
// the next chunk writes it again. A kill during the 65k prefill then
// resumes from this gap instead of token 0. The cache is not rewound:
// prefill is still using it.
var mlxKVParkCheckpointGap = 8192

// checkpointLiveKV writes the prefix prefill has already computed. It does
// not rewind. The end-of-request park still rewinds onto the stable prefix
// after decode; this only covers a process that dies while the prompt is in
// flight. A live offset past that prefix is left unwritten so the generation
// stub does not replace the file.
func (r *Runner) checkpointLiveKV() {
	// A quantize failure must not abort the prefill. The pipeline defers
	// skip their cleanup on panic, including the park at the end, and the
	// retry then cold-prefills the session.
	defer func() {
		if failure := recover(); failure != nil {
			slog.Error("mlx kv checkpoint panicked", "panic", failure)
		}
	}()
	if r == nil || r.Model == nil || !mlxKVParkEnabled() {
		return
	}
	c := &r.cache
	// The digest prefill sits on the probe caches while the pipeline has
	// already renamed this cache to bg:digest. A checkpoint here replaces
	// the Hermes file with that short prompt, and the next load of the
	// chat prefills every token.
	if c.probeAside || c.unkeyedRequest || len(c.caches) == 0 || len(c.lastSessionInputs) == 0 || strings.TrimSpace(c.lastPromptCacheKey) == "" {
		return
	}
	lookahead := c.draftLookahead
	if lookahead < 0 {
		lookahead = 0
	}
	maxOff := r.sessionParkMax(lookahead)
	live := c.minCacheOffset()
	if live <= 0 || live > maxOff || c.maxCacheOffset() != live {
		return
	}
	if meta, err := readKVParkMeta(r.modelName); err == nil && meta != nil {
		if parkFileWithin(meta, c.lastPromptCacheKey, c.lastSessionInputs, live, mlxKVParkCheckpointGap) {
			return
		}
		if parkFileKeepsLonger(meta, c.lastPromptCacheKey, c.lastSessionInputs, live, maxOff) {
			return
		}
	}
	res, err := r.writeParkAt(c, live, lookahead, false)
	if err != nil {
		slog.Warn("mlx kv checkpoint failed", "error", err, "offset", live)
		return
	}
	if res.Parked {
		slog.Info("mlx kv checkpoint", "model", r.modelName, "offset", res.Offset, "bytes", res.Bytes)
	}
}

// writeParkAt exports the caches at off and publishes the file. shorten is
// for the end-of-request park, which rewound and must make the next turn's
// prefix match that offset. A prefill checkpoint must not shorten: the
// rest of this prompt is still being evaluated.
func (r *Runner) writeParkAt(c *kvCache, off, lookahead int, shorten bool) (kvParkResult, error) {
	tokens, ok := parkTokenSpan(c.lastSessionInputs, off, lookahead)
	if !ok {
		return kvParkResult{Reason: "resume past prompt"}, nil
	}

	layers := make([]kvParkLayer, len(c.caches))
	arrays := make(map[string]*mlx.Array)
	var nbytes int
	for i, kv := range c.caches {
		layer, got, n, err := exportParkLayer(i, kv)
		if err != nil {
			return kvParkResult{}, err
		}
		if !got {
			return kvParkResult{Reason: fmt.Sprintf("layer %d cannot park", i)}, nil
		}
		nbytes += n
		if nbytes > mlxKVParkMaxBytes {
			return kvParkResult{Reason: "park larger than cap"}, nil
		}
		layers[i] = layer.meta
		for name, arr := range layer.arrays {
			arrays[name] = arr
		}
	}
	existing := int64(0)
	if r.modelName != "" && parkJSONExists(mlxKVParkDir(r.modelName)) {
		existing = parkDirBytes(mlxKVParkDir(r.modelName))
	}
	budget := parkWriteBudgetExisting(existing)
	// Kept so a write that fills the disk can requantize from the dense
	// export. optiq's 4-bit prefix fits this volume; if that write still
	// comes back full, 3-bit then 2-bit have to land or the next load
	// cold-prefills.
	srcs := captureParkDense(layers, arrays)
	nbytes64, fit := shrinkParkToBudget(layers, arrays, budget)
	if !fit {
		return kvParkResult{Reason: "park larger than free disk"}, nil
	}
	var err error
	for {
		nbytes = int(nbytes64)
		if len(arrays) > 0 {
			list := make([]*mlx.Array, 0, len(arrays))
			for _, arr := range arrays {
				list = append(list, arr)
			}
			mlx.Eval(list...)
		}
		meta := kvParkFile{
			Version:        mlxKVParkVersion,
			Model:          r.modelName,
			PromptCacheKey: c.lastPromptCacheKey,
			Tokens:         tokens,
			Offset:         off,
			Created:        time.Now().UTC(),
			Layers:         layers,
		}
		err = nil
		if parkPersistHook != nil {
			err = parkPersistHook(parkQuantBits(layers))
		}
		if err == nil {
			err = writeKVPark(r.modelName, meta, arrays)
		}
		if err == nil {
			break
		}
		next := 0
		if !parkAlwaysQuantize && diskFull(err) {
			next = nextParkWidth(parkQuantBits(layers))
		}
		if next == 0 {
			return kvParkResult{}, err
		}
		slog.Warn("mlx kv park disk full; narrowing", "bits", parkQuantBits(layers), "next", next, "error", err)
		restoreParkDense(srcs, layers, arrays)
		for i := range layers {
			quantizeParkLayerBits(arrays, &layers[i], next)
		}
		nbytes64 = parkArrayBytes(arrays)
		if nbytes64 > budget || parkQuantBits(layers) != next {
			return kvParkResult{Reason: "park larger than free disk"}, nil
		}
	}
	// Shorten only after the file is in place. Doing it first left the
	// in-memory prefix on the stub boundary when the quantize or the
	// rename failed, and the next turn no longer matched the live window.
	if shorten && off < len(c.lastSessionInputs) {
		c.lastSessionInputs = append([]int32(nil), c.lastSessionInputs[:off]...)
	}
	slog.Info("mlx kv parked",
		"model", r.modelName,
		"prompt_cache_key", c.lastPromptCacheKey,
		"offset", off,
		"tokens", len(tokens),
		"bytes", nbytes,
		"budget", budget,
		"quant_bits", parkQuantBits(layers),
	)
	return kvParkResult{Parked: true, Offset: off, Tokens: len(tokens), Bytes: nbytes}, nil
}

type exportedParkLayer struct {
	meta   kvParkLayer
	arrays map[string]*mlx.Array
}

func exportParkLayer(i int, kv cache.Cache) (exportedParkLayer, bool, int, error) {
	out := exportedParkLayer{arrays: map[string]*mlx.Array{}}
	if kv == nil {
		out.meta.Kind = "empty"
		return out, true, 0, nil
	}
	switch c := kv.(type) {
	case *cache.KVCache:
		k, v, offset, ok := c.ExportPark()
		if !ok {
			return out, false, 0, nil
		}
		kn, vn := fmt.Sprintf("l%d_k", i), fmt.Sprintf("l%d_v", i)
		out.meta = kvParkLayer{Kind: "kv", Offset: offset, Keys: kn, Values: vn}
		out.arrays[kn] = k
		out.arrays[vn] = v
		return out, true, k.NumBytes() + v.NumBytes(), nil
	case *cache.RotatingKVCache:
		k, v, offset, idx, ok := c.ExportPark()
		if !ok {
			return out, false, 0, nil
		}
		kn, vn := fmt.Sprintf("l%d_k", i), fmt.Sprintf("l%d_v", i)
		out.meta = kvParkLayer{Kind: "rotating", Offset: offset, Idx: idx, Keys: kn, Values: vn}
		out.arrays[kn] = k
		out.arrays[vn] = v
		return out, true, k.NumBytes() + v.NumBytes(), nil
	case *cache.RecurrentCache:
		conv, delta, offset, ok := c.ExportPark()
		if !ok {
			return out, false, 0, nil
		}
		cn, dn := fmt.Sprintf("l%d_conv", i), fmt.Sprintf("l%d_delta", i)
		out.meta = kvParkLayer{Kind: "recurrent", Offset: offset, Conv: cn, Delta: dn}
		out.arrays[cn] = conv
		out.arrays[dn] = delta
		return out, true, conv.NumBytes() + delta.NumBytes(), nil
	default:
		return out, false, 0, nil
	}
}

func mlxKVParkTmpDir(dir string) string { return dir + ".tmp" }

func mlxKVParkBackupDir(dir string) string { return dir + ".old" }

// mlxKVParkPrevDir is the checkpoint this file replaced. A reload builds
// one trie edge that ends at the parked offset. The next turn can diverge
// a few hundred tokens before that edge, and a sliding window cannot
// restore the middle of it, so the chat prefills the whole session. The
// previous checkpoint is still a prefix of that turn.
func mlxKVParkPrevDir(dir string) string { return dir + ".prev" }

func parkJSONExists(dir string) bool {
	_, err := os.Stat(filepath.Join(dir, "park.json"))
	return err == nil
}

// parkTmpReady is true only after the tensors have been written. A crash
// during SaveSafetensors leaves park.json and no marker, and that directory
// must not replace a good file.
func parkTmpReady(dir string) bool {
	if !parkJSONExists(dir) {
		return false
	}
	_, err := os.Stat(filepath.Join(dir, "park.ready"))
	return err == nil
}

// recoverKVParkDir puts a finished park back at dir after a kill between
// the rename steps. A half-written temp is removed. A finished temp is
// promoted. A backup left behind when the new directory did not land is
// restored.
func recoverKVParkDir(dir string) {
	bak := mlxKVParkBackupDir(dir)
	tmp := mlxKVParkTmpDir(dir)
	if parkJSONExists(dir) {
		os.RemoveAll(bak)
		if !parkTmpReady(tmp) {
			os.RemoveAll(tmp)
			return
		}
		if err := commitKVParkDir(dir); err != nil {
			slog.Warn("mlx kv park promote failed", "error", err)
			os.RemoveAll(tmp)
		}
		return
	}
	if parkTmpReady(tmp) {
		os.RemoveAll(dir)
		if err := os.Rename(tmp, dir); err != nil {
			slog.Warn("mlx kv park promote failed", "error", err)
			return
		}
		os.RemoveAll(bak)
		slog.Info("mlx kv park recovered", "from", "tmp")
		return
	}
	os.RemoveAll(tmp)
	if !parkJSONExists(bak) {
		return
	}
	os.RemoveAll(dir)
	if err := os.Rename(bak, dir); err != nil {
		slog.Warn("mlx kv park restore backup failed", "error", err)
		return
	}
	slog.Info("mlx kv park recovered", "from", "backup")
}

// commitKVParkDir publishes tmp as dir. The previous dir is renamed aside
// first and removed only after the new directory is in place, so a kill
// during the swap still leaves one complete file.
func commitKVParkDir(dir string) error {
	tmp := mlxKVParkTmpDir(dir)
	bak := mlxKVParkBackupDir(dir)
	if err := os.Rename(dir, bak); err != nil && !os.IsNotExist(err) {
		return err
	}
	if err := os.Rename(tmp, dir); err != nil {
		if parkJSONExists(bak) {
			os.RemoveAll(dir)
			_ = os.Rename(bak, dir)
		}
		return err
	}
	retainEarlierPark(dir, bak)
	return nil
}

// retainEarlierPark keeps bak when it is an earlier prefix of the file
// just published and the next checkpoint still fits on the volume.
// Otherwise the backup is removed, which is the crash-recovery path.
func retainEarlierPark(dir, bak string) {
	if !earlierParkPrefix(dir, bak) || !earlierParkFits(dir) {
		os.RemoveAll(bak)
		return
	}
	prev := mlxKVParkPrevDir(dir)
	os.RemoveAll(prev)
	if err := os.Rename(bak, prev); err != nil {
		os.RemoveAll(bak)
		slog.Warn("mlx kv park keep earlier prefix failed", "error", err)
	}
}

func earlierParkPrefix(dir, bak string) bool {
	cur, err := readParkMetaFile(filepath.Join(dir, "park.json"))
	if err != nil || cur == nil {
		return false
	}
	old, err := readParkMetaFile(filepath.Join(bak, "park.json"))
	if err != nil || old == nil {
		return false
	}
	if old.Offset <= 0 || old.Offset >= cur.Offset || len(old.Tokens) < old.Offset || len(cur.Tokens) < old.Offset {
		return false
	}
	if strings.TrimSpace(old.PromptCacheKey) == "" || strings.TrimSpace(old.PromptCacheKey) != strings.TrimSpace(cur.PromptCacheKey) {
		return false
	}
	return longestCommonPrefix(cur.Tokens, old.Tokens[:old.Offset]) >= old.Offset
}

// earlierParkFits reports that another copy the size of the new file
// still leaves the reserve. bak is already on disk. The next checkpoint
// writes a temp of about that size beside both copies.
func earlierParkFits(dir string) bool {
	free, ok := diskAvail(dir)
	if !ok {
		return false
	}
	need := parkDirBytes(dir) + int64(mlxKVParkReserveBytes)
	return need > 0 && int64(free) >= need
}

func parkDirBytes(dir string) int64 {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0
	}
	var n int64
	for _, entry := range entries {
		info, err := entry.Info()
		if err != nil {
			continue
		}
		n += info.Size()
	}
	return n
}

func readParkMetaFile(path string) (*kvParkFile, error) {
	body, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var meta kvParkFile
	if err := json.Unmarshal(body, &meta); err != nil {
		return nil, err
	}
	return &meta, nil
}

func writeKVPark(model string, meta kvParkFile, arrays map[string]*mlx.Array) (err error) {
	dir := mlxKVParkDir(model)
	recoverKVParkDir(dir)
	tmp := mlxKVParkTmpDir(dir)
	defer func() {
		if err != nil {
			os.RemoveAll(tmp)
		}
	}()
	if err = os.RemoveAll(tmp); err != nil {
		return err
	}
	if err := os.MkdirAll(tmp, 0o700); err != nil {
		return err
	}
	body, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	if err := os.WriteFile(filepath.Join(tmp, "park.json"), body, 0o600); err != nil {
		return err
	}
	if len(arrays) > 0 {
		if err := mlx.SaveSafetensors(filepath.Join(tmp, "park.safetensors"), arrays); err != nil {
			return err
		}
	}
	// Marker last. Recovery treats a temp without it as incomplete.
	if err := os.WriteFile(filepath.Join(tmp, "park.ready"), nil, 0o600); err != nil {
		return err
	}
	if err := commitKVParkDir(dir); err != nil {
		return err
	}
	sweepExpiredKVParks(time.Now())
	return nil
}

func sweepExpiredKVParks(now time.Time) {
	root := mlxKVParkRoot()
	entries, err := os.ReadDir(root)
	if err != nil {
		return
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		dir := filepath.Join(root, entry.Name())
		body, err := os.ReadFile(filepath.Join(dir, "park.json"))
		if err != nil {
			continue
		}
		var meta kvParkFile
		if err := json.Unmarshal(body, &meta); err != nil || now.Sub(meta.Created) > mlxKVParkTTL {
			os.RemoveAll(dir)
		}
	}
}

func (r *Runner) restoreKVPark() error {
	if r == nil || r.Model == nil || r.modelName == "" || !mlxKVParkEnabled() {
		return nil
	}
	sweepExpiredKVParks(time.Now())
	return r.restoreKVParkDir(mlxKVParkDir(r.modelName), true)
}

func (r *Runner) restoreKVParkDir(dir string, dropExpired bool) error {
	meta, tensors, err := readKVParkDir(dir)
	if err != nil {
		return err
	}
	if meta == nil {
		return nil
	}
	defer func() {
		if tensors != nil {
			tensors.Free()
		}
	}()
	if time.Since(meta.Created) > mlxKVParkTTL {
		slog.Info("mlx kv park expired", "model", r.modelName, "age", time.Since(meta.Created))
		if dropExpired {
			os.RemoveAll(dir)
		}
		return nil
	}
	wantTokens := meta.Offset + r.cache.draftLookahead
	if meta.Version != mlxKVParkVersion || meta.Model != r.modelName || meta.Offset <= 0 || len(meta.Tokens) != wantTokens {
		// Leave the file. A lookahead or version check that fails once
		// used to delete the only copy of the Hermes prefix, and the
		// next load prefilled all 65975 tokens.
		return fmt.Errorf("mlx kv park metadata does not match %s", r.modelName)
	}
	keys := r.cache.key(meta.Tokens)
	if len(keys) != meta.Offset {
		return fmt.Errorf("mlx kv park token span does not match offset %d", meta.Offset)
	}

	r.cache.ensureCaches(r.Model)
	if len(r.cache.caches) != len(meta.Layers) {
		return fmt.Errorf("mlx kv park has %d layers, model has %d", len(meta.Layers), len(r.cache.caches))
	}
	// InstallPark appends. An unkeyed prefill leaves tokens in these arrays,
	// the restored offset then misses, and reinstall gives up. The next
	// Hermes turn cold-prefills the whole prefix.
	for _, kv := range r.cache.caches {
		if kv != nil {
			kv.Free()
		}
	}
	for i, layer := range meta.Layers {
		kv := r.cache.caches[i]
		if err := installParkLayer(kv, layer, tensors); err != nil {
			r.cache.freeAll()
			// Keep the file. A transient install failure must not force the
			// next turn to cold-prefill the whole prefix.
			return fmt.Errorf("layer %d: %w", i, err)
		}
		if kv != nil && kv.Offset() != meta.Offset {
			r.cache.freeAll()
			return fmt.Errorf("layer %d offset %d, park %d", i, kv.Offset(), meta.Offset)
		}
	}
	if r.cache.minCacheOffset() != meta.Offset || r.cache.maxCacheOffset() != meta.Offset {
		r.cache.freeAll()
		return fmt.Errorf("restored layers disagree")
	}

	r.cache.ensureRoot()
	node := r.cache.root.appendChild(keys, meta.Offset)
	node.user = true
	node.promptCacheKey = meta.PromptCacheKey
	node.lastUsed = time.Now()
	r.cache.activePath = []*trieNode{r.cache.root, node}
	// The loaded KV is the prefix. Snapshot it now, while the caches still
	// sit at this offset. After the next reply the leaf is longer, and a
	// sliding window cannot rewind onto an edge that never captured one.
	r.cache.pageOut(node)
	r.cache.lastPromptCacheKey = meta.PromptCacheKey
	// Fast-path compares this prefix to the live cache offset. The extra
	// look-ahead tokens stay in the trie key only.
	r.cache.lastSessionInputs = append([]int32(nil), meta.Tokens[:meta.Offset]...)
	slog.Info("mlx kv park restored",
		"model", r.modelName,
		"prompt_cache_key", meta.PromptCacheKey,
		"offset", meta.Offset,
		"tokens", len(meta.Tokens),
		"age", time.Since(meta.Created),
	)
	return nil
}

// parkInstallBlocked reports that this exact file already failed to install
// twice. A new checkpoint is a different file and is not blocked.
func (r *Runner) parkInstallBlocked(meta *kvParkFile) bool {
	if r == nil || meta == nil || r.parkFailCount < 2 {
		return false
	}
	return r.parkFailOffset == meta.Offset && r.parkFailCreated.Equal(meta.Created)
}

func (r *Runner) noteParkInstallFailed(meta *kvParkFile) {
	if r == nil || meta == nil {
		return
	}
	if r.parkFailCount > 0 && r.parkFailOffset == meta.Offset && r.parkFailCreated.Equal(meta.Created) {
		r.parkFailCount++
		return
	}
	r.parkFailOffset = meta.Offset
	r.parkFailCreated = meta.Created
	r.parkFailCount = 1
}

// reinstallKVPark loads the park file when this prompt still starts with the
// parked session and the live KV does not. One failed install is retried on
// the next turn. A second failure of the same file is left for the next
// process so a corrupt dump is not dequantized on every request.
//
// The name on the file is not the session. An unkeyed gemma call during
// fulfillment was published as fulfill:complete:anon while the tensors were
// the Hermes prefix. Refusing that file because the key differed made the
// next load of hermes:20260922_223259_a963cf0f cold-prefill every token.
func (r *Runner) reinstallKVPark(inputs []int32, key string) bool {
	if r == nil || r.modelName == "" || !mlxKVParkEnabled() {
		return false
	}
	key = strings.TrimSpace(key)
	if key == "" {
		return false
	}
	meta, err := readKVParkMeta(r.modelName)
	if err != nil {
		return false
	}
	if meta == nil || meta.Offset <= 0 || len(meta.Tokens) < meta.Offset || longestCommonPrefix(inputs, meta.Tokens[:meta.Offset]) < meta.Offset {
		return r.reinstallEarlierPark(inputs, key)
	}
	if r.parkInstallBlocked(meta) {
		return false
	}
	live := r.cache.minCacheOffset()
	// The resident window already holds this file, or a longer prefix of
	// the same prompt. Installing again would free that tail. A shorter
	// window still has to load: tryExtend would keep it and prefill the
	// rest of the parked session. A window that has already run past the
	// tokens this prompt shares is not that prefix. tryExtend could not
	// rewind it, and leaving it resident makes the next turn prefill
	// from token 0 while the file still has the session.
	if !r.cache.reinstallOverLive && live >= meta.Offset && r.cache.livePrefixCovers(inputs) && r.cache.activePathCoversPrefix(inputs, meta.Offset) {
		r.claimParkedSession(meta, key)
		return false
	}
	if err := r.restoreKVPark(); err != nil {
		r.noteParkInstallFailed(meta)
		slog.Warn("mlx kv park reinstall failed", "model", r.modelName, "error", err, "attempts", r.parkFailCount)
		return false
	}
	r.parkFailCount = 0
	if r.cache.minCacheOffset() != meta.Offset {
		return false
	}
	r.claimParkedSession(meta, key)
	return true
}

// claimParkedSession gives the parked prefix this request's key. The tensors
// already match the prompt. begin refuses to extend a window whose key is
// still the name that was on the file, and the next load then prefills it.
func (r *Runner) claimParkedSession(meta *kvParkFile, key string) {
	if r == nil {
		return
	}
	key = strings.TrimSpace(key)
	if key == "" {
		return
	}
	r.cache.lastPromptCacheKey = key
	if len(r.cache.activePath) > 1 {
		if leaf := r.cache.activePath[len(r.cache.activePath)-1]; leaf != nil {
			leaf.promptCacheKey = key
			leaf.user = true
		}
	}
	if meta == nil || strings.TrimSpace(meta.PromptCacheKey) == key {
		return
	}
	meta.PromptCacheKey = key
	if err := touchKVPark(r.modelName, meta); err != nil {
		slog.Warn("mlx kv park retag failed", "model", r.modelName, "error", err)
	}
}

// parkFileCovers reports whether meta already stores this session through
// off, or close enough that rewriting the file is not worth a rewind.
// Age is not a reason to rewrite: the caller refreshes the timestamp, and
// rewriting the gemma prefix needs a second copy of the file on disk.
func parkFileCovers(meta *kvParkFile, key string, inputs []int32, off int) bool {
	return parkFileWithin(meta, key, inputs, off, mlxKVParkRewriteGap)
}

// parkFileWithin reports that meta already stores this session through off,
// or within gap tokens of it. gap is the rewrite threshold.
func parkFileWithin(meta *kvParkFile, key string, inputs []int32, off, gap int) bool {
	if meta == nil || off <= 0 || gap <= 0 || strings.TrimSpace(meta.PromptCacheKey) != strings.TrimSpace(key) {
		return false
	}
	if meta.Offset <= 0 || meta.Offset > off || off-meta.Offset >= gap {
		return false
	}
	if len(meta.Tokens) < meta.Offset {
		return false
	}
	return longestCommonPrefix(inputs, meta.Tokens[:meta.Offset]) >= meta.Offset
}

// parkFileKeepsLonger reports that meta already holds a longer prefix than
// this turn can save. Callers pass sessionParkMax as stable, including the
// stub trim the runner applies when PromptStableLen is 0. A same-key file
// stays when this prompt still begins with those tokens, so a client timeout
// halfway through the prefill does not replace a finished session with the
// prefix reached so far. A file that continues past stable is the generation
// stub. The next turn does not replay it, and a restored sliding window that
// ends there is freed.
// A different key stays when it is longer by more than a generation stub.
// One file per model, and a short checkpoint must not discard the session
// that was expensive to prefill. A file that is only the stub ahead is not
// that session: keeping it skips this write, the next load restores the
// stub under the other key, and this chat cold-prefills.
// A longer different key used to replace the file outright. Fulfillment on
// gemma4:26b-optiq reached 64934 tokens. A Hermes checkpoint below that
// was the only copy of the prefix, and the retry prefilled all 65975.
// datedAgentSessionKey is the Hermes id shape (hermes:YYYYMMDD_…). A
// digest file does not match, so the chat can still replace that.
var datedAgentSessionKey = regexp.MustCompile(`^[a-z][a-z0-9_-]*:\d{8}_`)

func parkFileKeepsLonger(meta *kvParkFile, key string, inputs []int32, off, stable int) bool {
	if meta == nil || off <= 0 || meta.Offset <= 0 || len(meta.Tokens) < meta.Offset {
		return false
	}
	same := strings.TrimSpace(meta.PromptCacheKey) == strings.TrimSpace(key)
	if meta.Offset <= off {
		// This write is longer. The same session should publish the grown
		// prefix. Another key must not discard a dated agent park; a short
		// digest file is not that park and the chat has to replace it.
		if same || time.Since(meta.Created) > mlxKVParkTTL {
			return false
		}
		fileKey := strings.TrimSpace(meta.PromptCacheKey)
		writeKey := strings.TrimSpace(key)
		if !datedAgentSessionKey.MatchString(fileKey) || datedAgentSessionKey.MatchString(writeKey) {
			return false
		}
		return true
	}
	if !same {
		// A different session does not pin an abandoned file. The same
		// session does: a timeout halfway through must not replace it
		// just because the timestamp lapsed while the process was idle.
		if time.Since(meta.Created) > mlxKVParkTTL {
			return false
		}
		if meta.Offset-off <= mlxKVParkForeignSlack {
			return false
		}
		return true
	}
	if stable > 0 && meta.Offset > stable {
		return false
	}
	return longestCommonPrefix(inputs, meta.Tokens[:meta.Offset]) >= meta.Offset
}

// touchKVPark resets the file's expiry. The tensors stay. A keep-alive
// unload otherwise leaves a file that expires as the process dies, and the
// next load deletes it and cold-prefills the session.
func touchKVPark(model string, meta *kvParkFile) error {
	if meta == nil || model == "" {
		return nil
	}
	meta.Created = time.Now().UTC()
	if err := writeParkMeta(mlxKVParkDir(model), meta); err != nil {
		return err
	}
	// The earlier checkpoint is what a divergent turn reloads. Sweeping it
	// on its original timestamp, while the longer file is refreshed, leaves
	// the next load with one edge it cannot rewind.
	return touchEarlierParkCreated(model, meta.Created)
}

func writeParkMeta(dir string, meta *kvParkFile) error {
	body, err := json.Marshal(meta)
	if err != nil {
		return err
	}
	path := filepath.Join(dir, "park.json")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, body, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func touchEarlierParkCreated(model string, created time.Time) error {
	dir := mlxKVParkPrevDir(mlxKVParkDir(model))
	meta, err := readParkMetaFile(filepath.Join(dir, "park.json"))
	if err != nil || meta == nil {
		return err
	}
	meta.Created = created
	return writeParkMeta(dir, meta)
}

// ParkKeepsSession reports that key still has an unexpired park file whose
// tokens start with the chain. The prompt chain stores the IDs that file
// was built from. Dropping those IDs while the file is still valid makes
// the next turn tokenize the prompt again, miss the prefix, and prefill
// the whole session. A file for the same key with a different sequence
// must not keep the old IDs: the splice would diverge at token 0.
func ParkKeepsSession(key string, tokens []int) bool {
	key = strings.TrimSpace(key)
	if key == "" || len(tokens) == 0 || !mlxKVParkEnabled() {
		return false
	}
	root := mlxKVParkRoot()
	entries, err := os.ReadDir(root)
	if err != nil {
		return false
	}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.HasSuffix(name, ".tmp") || strings.HasSuffix(name, ".old") {
			continue
		}
		meta, err := readParkMetaFile(filepath.Join(root, name, "park.json"))
		if err != nil || meta == nil || meta.Offset <= 0 || len(meta.Tokens) < meta.Offset {
			continue
		}
		if strings.TrimSpace(meta.PromptCacheKey) != key {
			continue
		}
		if time.Since(meta.Created) > mlxKVParkTTL {
			continue
		}
		if parkTokensSharePrefix(tokens, meta.Tokens[:meta.Offset]) {
			return true
		}
	}
	return false
}

// parkTokensSharePrefix reports that one sequence is the start of the other.
// The chain can be the stable prefix of a longer checkpoint, or the file can
// be an earlier checkpoint of the chain. Either one still resumes.
func parkTokensSharePrefix(chain []int, parked []int32) bool {
	n := len(chain)
	if len(parked) < n {
		n = len(parked)
	}
	if n == 0 {
		return false
	}
	for i := 0; i < n; i++ {
		if int32(chain[i]) != parked[i] {
			return false
		}
	}
	return true
}

func readKVParkMeta(model string) (*kvParkFile, error) {
	dir := mlxKVParkDir(model)
	recoverKVParkDir(dir)
	body, err := os.ReadFile(filepath.Join(dir, "park.json"))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	var meta kvParkFile
	if err := json.Unmarshal(body, &meta); err != nil {
		return nil, err
	}
	return &meta, nil
}

// parkWriteBudget is how many bytes the park file may use. Unknown free
// space uses a 2 GiB fallback so a ~5 GiB bf16 gemma prefix is quantized
// instead of filling the disk and then failing the write.
// parkBudgetLimit, when positive, caps the park file below the free-disk
// room. Tests set it so the 4-bit gemma width is skipped.
var parkBudgetLimit int64

func parkWriteBudget() int64 {
	return parkWriteBudgetExisting(0)
}

// parkWriteBudgetExisting is the byte cap for the next park file. existing
// is the file this write replaces. That file is the only rewind point when
// the next turn stops a few hundred tokens short of the new offset, and a
// sliding window cannot restore the middle of an edge. Leaving half the
// room for it keeps the copy. Using the whole room writes a dense gemma
// prefix, the copy is deleted, and that turn prefills all 65975 tokens.
func parkWriteBudgetExisting(existing int64) int64 {
	root := mlxKVParkRoot()
	if err := os.MkdirAll(root, 0o700); err != nil {
		slog.Warn("mlx kv park dir", "path", root, "error", err)
	}
	budget := parkBudgetLeavingEarlier(parkBudgetFromFree(diskAvail(root)), existing)
	if parkBudgetLimit > 0 && (budget <= 0 || parkBudgetLimit < budget) {
		return parkBudgetLimit
	}
	return budget
}

// parkBudgetLeavingEarlier halves the room when a park file is already
// on disk. The replaced file is kept as the earlier checkpoint only when
// the new file leaves that much free.
func parkBudgetLeavingEarlier(budget, existing int64) int64 {
	if existing > 0 && budget > 0 {
		return budget / 2
	}
	return budget
}

func parkBudgetFromFree(free uint64, ok bool) int64 {
	capBytes := int64(mlxKVParkMaxBytes)
	if !ok {
		return int64(mlxKVParkFallbackBudget)
	}
	room := int64(free) - int64(mlxKVParkReserveBytes)
	if room < 0 {
		return 0
	}
	if room < capBytes {
		return room
	}
	return capBytes
}

func diskAvail(path string) (uint64, bool) {
	var st syscall.Statfs_t
	if err := syscall.Statfs(path, &st); err != nil || st.Bsize <= 0 {
		return 0, false
	}
	return st.Bavail * uint64(st.Bsize), true
}

func parkArrayBytes(arrays map[string]*mlx.Array) int64 {
	var n int64
	for _, arr := range arrays {
		if arr != nil {
			n += int64(arr.NumBytes())
		}
	}
	return n
}

func parkQuantBits(layers []kvParkLayer) int {
	for _, layer := range layers {
		if layer.Bits > 0 {
			return layer.Bits
		}
	}
	return 0
}

// parkAlwaysQuantize forces the 4-bit file even when the dense tensors
// already fit. The gemma prefix does not fit; tests of that resume path set this.
var parkAlwaysQuantize bool

// parkPersistHook, when set, runs before the park file is written. Tests
// return ENOSPC so a full volume falls through to the next narrower width.
var parkPersistHook func(bits int) error

func nextParkWidth(bits int) int {
	switch bits {
	case 0, 8:
		return mlxKVParkQuantBits
	case mlxKVParkQuantBits:
		return 3
	case 3:
		return 2
	default:
		return 0
	}
}

func diskFull(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, syscall.ENOSPC) {
		return true
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "no space") || strings.Contains(msg, "disk full")
}

// shrinkParkToBudget quantizes KV tensors until the file fits. 4-bit is
// preferred. 3-bit and then 2-bit are used when the volume cannot hold the
// 4-bit gemma prefix. Dense bf16 is restored on load. A layer whose last
// dimension is not a multiple of the group size stays dense.
func shrinkParkToBudget(layers []kvParkLayer, arrays map[string]*mlx.Array, budget int64) (int64, bool) {
	n := parkArrayBytes(arrays)
	if budget <= 0 {
		return n, false
	}
	if n <= budget && !parkAlwaysQuantize {
		return n, true
	}
	srcs := captureParkDense(layers, arrays)
	widths := []int{mlxKVParkQuantBits, 3, 2}
	if parkAlwaysQuantize {
		widths = []int{mlxKVParkQuantBits}
	}
	var last int64
	for _, bits := range widths {
		// Quantizing the 65k prefix to a width that cannot fit allocates
		// another gigabyte and then throws it away. The shape math matches
		// the affine file (packed values plus fp16 scale and bias per group).
		if est := estimateParkQuantBytes(srcs, layers, arrays, bits); est > budget {
			last = est
			continue
		}
		restoreParkDense(srcs, layers, arrays)
		for i := range layers {
			quantizeParkLayerBits(arrays, &layers[i], bits)
		}
		last = parkArrayBytes(arrays)
		if last <= budget {
			return last, true
		}
	}
	return last, false
}

// affineQuantBytes is the on-disk size of one affine tensor. group 64 and
// fp16 scale+bias match mlx affine quantize for a last dimension that
// divides the group. The packed-byte round-up covers a short tail.
func affineQuantBytes(elements int64, bits int) int64 {
	if elements <= 0 || bits <= 0 {
		return 0
	}
	group := int64(mlxKVParkQuantGroup)
	groups := (elements + group - 1) / group
	packed := (elements*int64(bits) + 7) / 8
	return packed + groups*4
}

func arrayElements(a *mlx.Array) int64 {
	if a == nil || a.NumDims() == 0 {
		return 0
	}
	n := int64(1)
	for i := 0; i < a.NumDims(); i++ {
		d := int64(a.Dim(i))
		if d <= 0 {
			return 0
		}
		n *= d
	}
	return n
}

// estimateParkQuantBytes is the file size if every KV and rotating layer is
// quantized to bits. Recurrent state stays dense; it is already small.
func estimateParkQuantBytes(srcs []parkDenseSrc, layers []kvParkLayer, arrays map[string]*mlx.Array, bits int) int64 {
	var n int64
	for _, src := range srcs {
		n += affineQuantBytes(arrayElements(src.k), bits)
		n += affineQuantBytes(arrayElements(src.v), bits)
	}
	for _, layer := range layers {
		if layer.Kind != "recurrent" {
			continue
		}
		if a := arrays[layer.Conv]; a != nil {
			n += int64(a.NumBytes())
		}
		if a := arrays[layer.Delta]; a != nil {
			n += int64(a.NumBytes())
		}
	}
	return n
}

type parkDenseSrc struct {
	kName, vName string
	k, v         *mlx.Array
}

func captureParkDense(layers []kvParkLayer, arrays map[string]*mlx.Array) []parkDenseSrc {
	out := make([]parkDenseSrc, len(layers))
	for i, layer := range layers {
		if layer.Kind != "kv" && layer.Kind != "rotating" {
			continue
		}
		out[i] = parkDenseSrc{kName: layer.Keys, vName: layer.Values, k: arrays[layer.Keys], v: arrays[layer.Values]}
	}
	return out
}

func restoreParkDense(srcs []parkDenseSrc, layers []kvParkLayer, arrays map[string]*mlx.Array) {
	for i, src := range srcs {
		if src.k == nil || src.v == nil {
			continue
		}
		dropParkLayerArrays(arrays, layers[i])
		layers[i].Keys = src.kName
		layers[i].Values = src.vName
		layers[i].Bits = 0
		layers[i].Group = 0
		layers[i].Elem = 0
		layers[i].KScales = ""
		layers[i].KBiases = ""
		layers[i].VScales = ""
		layers[i].VBiases = ""
		arrays[src.kName] = src.k
		arrays[src.vName] = src.v
	}
}

func dropParkLayerArrays(arrays map[string]*mlx.Array, layer kvParkLayer) {
	for _, name := range []string{
		layer.Keys, layer.Values, layer.KScales, layer.KBiases, layer.VScales, layer.VBiases,
	} {
		if name != "" {
			delete(arrays, name)
		}
	}
}

func quantizeParkLayer(arrays map[string]*mlx.Array, layer *kvParkLayer) bool {
	return quantizeParkLayerBits(arrays, layer, mlxKVParkQuantBits)
}

func quantizeParkLayerBits(arrays map[string]*mlx.Array, layer *kvParkLayer, bits int) bool {
	if layer == nil || layer.Bits > 0 || (layer.Kind != "kv" && layer.Kind != "rotating") {
		return false
	}
	if bits < 2 || bits > 8 || bits == 7 {
		return false
	}
	k, v := arrays[layer.Keys], arrays[layer.Values]
	if !parkQuantOK(k) || !parkQuantOK(v) {
		return false
	}
	kq, ks, kb := mlx.Quantize(k, mlxKVParkQuantGroup, bits, "affine")
	vq, vs, vb := mlx.Quantize(v, mlxKVParkQuantGroup, bits, "affine")
	if kq == nil || ks == nil || vq == nil || vs == nil {
		return false
	}
	mlx.Eval(kq, ks, kb, vq, vs, vb)
	packed := int64(kq.NumBytes() + vq.NumBytes() + ks.NumBytes() + vs.NumBytes())
	if kb != nil {
		packed += int64(kb.NumBytes())
	}
	if vb != nil {
		packed += int64(vb.NumBytes())
	}
	if packed >= int64(k.NumBytes()+v.NumBytes()) {
		return false
	}
	kn, vn := layer.Keys, layer.Values
	delete(arrays, kn)
	delete(arrays, vn)
	arrays[kn+"_q"] = kq
	arrays[kn+"_s"] = ks
	arrays[vn+"_q"] = vq
	arrays[vn+"_s"] = vs
	layer.Keys = kn + "_q"
	layer.Values = vn + "_q"
	layer.KScales = kn + "_s"
	layer.VScales = vn + "_s"
	if kb != nil {
		arrays[kn+"_b"] = kb
		layer.KBiases = kn + "_b"
	}
	if vb != nil {
		arrays[vn+"_b"] = vb
		layer.VBiases = vn + "_b"
	}
	layer.Bits = bits
	layer.Group = mlxKVParkQuantGroup
	layer.Elem = int(k.DType())
	return true
}

func parkQuantOK(a *mlx.Array) bool {
	if a == nil || a.NumDims() == 0 {
		return false
	}
	last := a.Dim(a.NumDims() - 1)
	if last <= 0 || last%mlxKVParkQuantGroup != 0 {
		return false
	}
	switch a.DType() {
	case mlx.DTypeFloat16, mlx.DTypeBFloat16, mlx.DTypeFloat32:
		return true
	default:
		return false
	}
}

func materializeParkKV(layer kvParkLayer, tensors *mlx.SafetensorsFile) (k, v *mlx.Array, err error) {
	if tensors == nil {
		return nil, nil, fmt.Errorf("park tensors missing")
	}
	k, v = tensors.Get(layer.Keys), tensors.Get(layer.Values)
	if k == nil || v == nil {
		return nil, nil, fmt.Errorf("park tensors missing")
	}
	if layer.Bits == 0 {
		return k, v, nil
	}
	ks, vs := tensors.Get(layer.KScales), tensors.Get(layer.VScales)
	if ks == nil || vs == nil {
		return nil, nil, fmt.Errorf("quantized park tensors missing")
	}
	group := layer.Group
	if group <= 0 {
		group = mlxKVParkQuantGroup
	}
	var kb, vb *mlx.Array
	if layer.KBiases != "" {
		kb = tensors.Get(layer.KBiases)
	}
	if layer.VBiases != "" {
		vb = tensors.Get(layer.VBiases)
	}
	k = mlx.Dequantize(k, ks, kb, group, layer.Bits, "affine", nil)
	v = mlx.Dequantize(v, vs, vb, group, layer.Bits, "affine", nil)
	elem := mlx.DType(layer.Elem)
	if layer.Elem != 0 {
		if k.DType() != elem {
			k = k.AsType(elem)
		}
		if v.DType() != elem {
			v = v.AsType(elem)
		}
	}
	mlx.Eval(k, v)
	return k, v, nil
}

func installParkLayer(kv cache.Cache, layer kvParkLayer, tensors *mlx.SafetensorsFile) error {
	if layer.Kind != "empty" && tensors == nil {
		return fmt.Errorf("park tensors missing")
	}
	switch layer.Kind {
	case "empty":
		if kv != nil {
			return fmt.Errorf("park layer is empty but model has a cache")
		}
		return nil
	case "kv":
		c, ok := kv.(*cache.KVCache)
		if !ok {
			return fmt.Errorf("park layer is kv, model cache is %T", kv)
		}
		k, v, err := materializeParkKV(layer, tensors)
		if err != nil || !c.InstallPark(k, v, layer.Offset) {
			if err != nil {
				return err
			}
			return fmt.Errorf("install kv failed")
		}
		return nil
	case "rotating":
		c, ok := kv.(*cache.RotatingKVCache)
		if !ok {
			return fmt.Errorf("park layer is rotating, model cache is %T", kv)
		}
		k, v, err := materializeParkKV(layer, tensors)
		if err != nil || !c.InstallPark(k, v, layer.Offset, layer.Idx) {
			if err != nil {
				return err
			}
			return fmt.Errorf("install rotating kv failed")
		}
		return nil
	case "recurrent":
		c, ok := kv.(*cache.RecurrentCache)
		if !ok {
			return fmt.Errorf("park layer is recurrent, model cache is %T", kv)
		}
		conv, delta := tensors.Get(layer.Conv), tensors.Get(layer.Delta)
		if conv == nil || delta == nil || !c.InstallPark(conv, delta, layer.Offset) {
			return fmt.Errorf("install recurrent state failed")
		}
		return nil
	default:
		return fmt.Errorf("unknown park layer %q", layer.Kind)
	}
}

// reinstallEarlierPark loads the checkpoint kept behind the current file
// when this prompt diverges before that file's offset. The live window is
// left alone when it already covers a longer prefix of the same prompt.
func (r *Runner) reinstallEarlierPark(inputs []int32, key string) bool {
	if r == nil || r.modelName == "" {
		return false
	}
	dir := mlxKVParkPrevDir(mlxKVParkDir(r.modelName))
	meta, err := readParkMetaFile(filepath.Join(dir, "park.json"))
	if err != nil || meta == nil || meta.Offset <= 0 || len(meta.Tokens) < meta.Offset {
		return false
	}
	if time.Since(meta.Created) > mlxKVParkTTL {
		return false
	}
	if longestCommonPrefix(inputs, meta.Tokens[:meta.Offset]) < meta.Offset {
		return false
	}
	if r.parkInstallBlocked(meta) {
		return false
	}
	live := r.cache.minCacheOffset()
	if live >= meta.Offset && r.cache.livePrefixCovers(inputs) {
		r.claimParkedSession(meta, key)
		return false
	}
	if err := r.restoreKVParkDir(dir, false); err != nil {
		r.noteParkInstallFailed(meta)
		slog.Warn("mlx kv park earlier prefix failed", "model", r.modelName, "error", err, "offset", meta.Offset)
		return false
	}
	if r.cache.minCacheOffset() != meta.Offset {
		return false
	}
	r.parkFailCount = 0
	r.claimParkedSession(meta, key)
	slog.Info("mlx kv park resumed earlier prefix", "model", r.modelName, "offset", meta.Offset, "prompt_cache_key", key)
	return true
}

func readKVPark(model string) (*kvParkFile, *mlx.SafetensorsFile, error) {
	dir := mlxKVParkDir(model)
	recoverKVParkDir(dir)
	return readKVParkDir(dir)
}

func readKVParkDir(dir string) (*kvParkFile, *mlx.SafetensorsFile, error) {
	body, err := os.ReadFile(filepath.Join(dir, "park.json"))
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil, nil
		}
		return nil, nil, err
	}
	var meta kvParkFile
	if err := json.Unmarshal(body, &meta); err != nil {
		return nil, nil, err
	}
	stPath := filepath.Join(dir, "park.safetensors")
	if _, err := os.Stat(stPath); err != nil {
		if os.IsNotExist(err) {
			return &meta, nil, nil
		}
		return nil, nil, err
	}
	tensors, err := mlx.LoadSafetensorsNative(stPath)
	if err != nil {
		return nil, nil, err
	}
	return &meta, tensors, nil
}
