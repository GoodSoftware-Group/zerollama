package neuronmap

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

// ErrExpertNeverSelected means the MoE expert was not routed on any scored token.
var ErrExpertNeverSelected = errors.New("expert never selected")

// Generater runs one greedy chat turn with an optional single-neuron steer.
// expertHits is the selection count for the pushed expert on its layer (0 when
// never routed). Dense pushes leave expertHits at 0 with ok=false from the helper.
type Generater interface {
	Generate(ctx context.Context, prompt string, layer int, expert *int, n int, raw float32) (text string, expertHits int, err error)
}

// MapOpts configures a mapping run.
type MapOpts struct {
	Model       string
	Fingerprint neuroncatalog.Fingerprint
	BlobDigest  string // weight blob digest; stamped on measured rows for atlas causal link
	// Norms is layer -> per-channel L2 for dense maps.
	Norms map[int][]float32
	// ExpertNorms is layer -> expert -> per-channel L2 for MoE maps.
	ExpertNorms   map[int]map[int][]float32
	Prompts       []string
	HeldOut       int
	Controls      int
	Candidates    []Candidate // empty → seed addresses for fingerprint
	Layer         int         // used with Sample/All
	Expert        *int        // required for MoE sample/all; stamped on candidates
	Sample        int
	All           bool
	Yes           bool
	NumPredict    int // recorded only; Generater enforces
	Seed          int64
	Checkpoint    *CheckpointStore
	CollapseProbe []float32
	CollapseChans int
	// FileDense is set when column-norms accepted only a dense down.
	FileDense bool
	// FileRouted is set when column-norms accepted only an expert down.
	FileRouted bool
}

// Candidate is one channel to calibrate.
type Candidate struct {
	Layer  int
	Expert *int // nil = dense
	N      int
	Label  string // optional hint from seed
}

// MapResult is the measured catalog rows plus metadata.
type MapResult struct {
	PromptHash      string
	CollapseByLayer map[int]float32
	Rows            []neuroncatalog.Record
	EstimateTokens  int64
}

// EstimateTokens rough upper bound for --all confirm.
func EstimateTokens(channels, signs, rungs, prompts, numPredict int) int64 {
	return int64(channels) * int64(signs) * int64(rungs) * int64(prompts) * int64(numPredict)
}

// RunMap executes collapse calibration then candidate confirm sweeps.
func RunMap(ctx context.Context, gen Generater, opts MapOpts) (MapResult, error) {
	if gen == nil {
		return MapResult{}, fmt.Errorf("generater is required")
	}
	prompts := opts.Prompts
	if len(prompts) == 0 {
		prompts = append([]string(nil), DefaultPrompts...)
	}
	heldOut := opts.HeldOut
	if heldOut <= 0 {
		heldOut = DefaultHeldOut
	}
	controls := opts.Controls
	if controls <= 0 {
		controls = DefaultControls
	}
	numPredict := opts.NumPredict
	if numPredict <= 0 {
		numPredict = DefaultNumPredict
	}
	probe := opts.CollapseProbe
	if len(probe) == 0 {
		probe = append([]float32(nil), DefaultCollapseProbeLengths...)
	}
	collapseChans := opts.CollapseChans
	if collapseChans <= 0 {
		collapseChans = DefaultCollapseChannels
	}

	cands, err := resolveCandidates(opts)
	if err != nil {
		return MapResult{}, err
	}
	if len(cands) == 0 {
		return MapResult{}, fmt.Errorf("no candidates: pass --neurons, or use a fingerprint that matches the seed, or --sample/--all")
	}

	layers := map[int]struct{}{}
	for _, c := range cands {
		layers[c.Layer] = struct{}{}
	}

	rng := rand.New(rand.NewSource(opts.Seed))
	if opts.Seed == 0 {
		rng = rand.New(rand.NewSource(42))
	}

	collapseExpert := map[int]*int{}
	for _, c := range cands {
		if _, ok := collapseExpert[c.Layer]; ok {
			continue
		}
		if c.Expert != nil {
			e := *c.Expert
			collapseExpert[c.Layer] = &e
		} else if opts.Expert != nil {
			e := *opts.Expert
			collapseExpert[c.Layer] = &e
		}
	}
	collapseByLayer := map[int]float32{}
	for layer := range layers {
		expert := collapseExpert[layer]
		norms := normsForLayer(opts, layer, expert)
		if len(norms) == 0 {
			return MapResult{}, fmt.Errorf("missing column norms for layer %d", layer)
		}
		cl, err := measureCollapse(ctx, gen, opts.Checkpoint, layer, expert, norms, prompts[:min(len(prompts), 2)], probe, collapseChans, rng)
		if err != nil {
			return MapResult{}, fmt.Errorf("layer %d collapse: %w", layer, err)
		}
		collapseByLayer[layer] = cl
	}

	pick, held := SplitHeldOut(prompts, heldOut)
	mintOK := CanMintSwitch(len(prompts), len(held), controls)

	var rows []neuroncatalog.Record
	for _, cand := range cands {
		row, err := calibrateCandidate(ctx, gen, opts, cand, collapseByLayer[cand.Layer], pick, held, controls, mintOK, rng)
		if errors.Is(err, ErrExpertNeverSelected) {
			continue
		}
		if err != nil {
			return MapResult{}, err
		}
		rows = append(rows, row)
	}

	return MapResult{
		PromptHash:      hashPrompts(prompts),
		CollapseByLayer: collapseByLayer,
		Rows:            rows,
		EstimateTokens:  EstimateTokens(len(cands), 2, len(LadderFractions), len(prompts), numPredict),
	}, nil
}

func isMoEArchitecture(arch string) bool {
	switch strings.TrimSpace(arch) {
	case "qwen2moe", "qwen3moe", "qwen3vlmoe", "qwen35moe", "qwen3next", "gptoss", "gpt-oss", "nemotron_h_moe", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "hunyuan-moe", "clover_moe", "granitemoe", "bailingmoe", "deepseek4", "deepseek41", "qwen4exp", "kolibri1":
		return true
	default:
		return false
	}
}

func isMixedArchitecture(arch string) bool {
	switch strings.TrimSpace(arch) {
	case "gemma4", "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "llama4", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "nomic-bert-moe", "mistral3", "minicpm", "granite", "dflash":
		return true
	default:
		return false
	}
}

func kimiK3Shared(arch string, expert *int) bool {
	a := strings.TrimSpace(arch)
	return (a == "kimi-k3" || a == "kimi-k31") && expert != nil && *expert == api.ExpertShared
}

func refusesSharedExpert(arch string) bool {
	switch strings.TrimSpace(arch) {
	case "gptoss", "gpt-oss", "gemma4", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "nomic-bert-moe", "qwen3moe", "qwen3vlmoe", "mistral3", "llama", "llama-embed":
		return true
	default:
		return false
	}
}

// splitFileArchitecture is a graph that stores either a dense down on every
// layer or routed downs on every layer. A fingerprint still accepts both.
func splitFileArchitecture(arch string) bool {
	switch strings.TrimSpace(arch) {
	case "minicpm", "granite", "mistral3", "dflash", "granite_swa", "granitehybrid":
		return true
	default:
		return false
	}
}

func splitFileDowns(arch string, tensorNames []string) (dense, exps bool) {
	if !splitFileArchitecture(arch) {
		return false, false
	}
	for _, name := range tensorNames {
		if !strings.HasPrefix(name, "blk.") {
			continue
		}
		if strings.HasSuffix(name, ".ffn_down_exps.weight") {
			exps = true
			continue
		}
		if strings.HasSuffix(name, ".ffn_down.weight") {
			dense = true
		}
	}
	return dense, exps
}

// SplitFileRoutedOnly reports a split-file architecture whose tensors are routed
// downs and not dense downs. A file that still has a dense down stays on that read.
func SplitFileRoutedOnly(arch string, tensorNames []string) bool {
	dense, exps := splitFileDowns(arch, tensorNames)
	return exps && !dense
}

// SplitFileDenseOnly reports a split-file architecture whose tensors are dense
// downs and not routed downs. A file that still has an expert down stays on that read.
func SplitFileDenseOnly(arch string, tensorNames []string) bool {
	dense, exps := splitFileDowns(arch, tensorNames)
	return dense && !exps
}

// MapFileGates reports the address class column-norms already accepted.
// denseLayers is the number of layers with a dense norm vector.
// expertLayers is the number of layers with any expert norm vector.
// A fingerprint alone leaves both results false.
func MapFileGates(arch string, denseLayers, expertLayers int) (fileDense, fileRouted bool) {
	switch strings.TrimSpace(arch) {
	case "granitemoe":
		fileDense = denseLayers > 0 && expertLayers == 0
	case "llama", "llama-embed":
		fileRouted = expertLayers > 0
	case "minicpm", "granite", "mistral3", "dflash", "granite_swa", "granitehybrid":
		fileDense = denseLayers > 0 && expertLayers == 0
		fileRouted = expertLayers > 0 && denseLayers == 0
	}
	return fileDense, fileRouted
}

func resolveCandidates(opts MapOpts) ([]Candidate, error) {
	arch := strings.TrimSpace(opts.Fingerprint.Architecture)
	moe := isMoEArchitecture(arch)
	mixed := isMixedArchitecture(arch)
	if opts.FileDense && (arch == "granitemoe" || splitFileArchitecture(arch)) {
		moe = false
		if splitFileArchitecture(arch) {
			mixed = false
		}
	}
	if opts.FileRouted && (arch == "llama" || arch == "llama-embed" || splitFileArchitecture(arch)) {
		moe = true
	}
	if moe && opts.Expert == nil && len(opts.Candidates) == 0 {
		return nil, fmt.Errorf("architecture %s requires --expert", arch)
	}
	if !moe && !mixed && opts.Expert != nil && !kimiK3Shared(arch, opts.Expert) {
		return nil, fmt.Errorf("architecture %s does not accept --expert", arch)
	}
	if refusesSharedExpert(arch) && opts.Expert != nil && *opts.Expert == api.ExpertShared {
		return nil, fmt.Errorf("architecture %s has no shared expert", arch)
	}
	stamp := func(c Candidate) Candidate {
		if c.Expert == nil && opts.Expert != nil {
			e := *opts.Expert
			c.Expert = &e
		}
		return c
	}
	if len(opts.Candidates) > 0 {
		out := make([]Candidate, len(opts.Candidates))
		for i, c := range opts.Candidates {
			c = stamp(c)
			if moe && c.Expert == nil && arch != "nemotron_h_moe" {
				return nil, fmt.Errorf("architecture %s requires --expert (or L.E.N / L.S.N addresses)", arch)
			}
			if !moe && !mixed && c.Expert != nil && !kimiK3Shared(arch, c.Expert) {
				return nil, fmt.Errorf("architecture %s does not accept neurons[].expert", arch)
			}
			if refusesSharedExpert(arch) && c.Expert != nil && *c.Expert == api.ExpertShared {
				return nil, fmt.Errorf("architecture %s has no shared expert", arch)
			}
			// When column norms are loaded, bound n to that layer/address width
			// (gemma4 catalog ceiling can be wider than this tensor).
			if norms := normsForLayer(opts, c.Layer, c.Expert); len(norms) > 0 {
				if c.N < 0 || c.N >= len(norms) {
					return nil, fmt.Errorf("n %d out of range [0,%d) for layer %d", c.N, len(norms), c.Layer)
				}
			}
			out[i] = c
		}
		return out, nil
	}
	if opts.All || opts.Sample > 0 {
		layer := opts.Layer
		ff := opts.Fingerprint.FeedForward
		// Prefer the tensor width for this layer/address so a catalog ceiling
		// (e.g. gemma4 max of dense+exps) does not walk past a shorter tensor.
		if norms := normsForLayer(opts, layer, opts.Expert); len(norms) > 0 {
			ff = len(norms)
		}
		if ff <= 0 {
			return nil, fmt.Errorf("feed_forward_length missing")
		}
		if layer < 0 || layer >= opts.Fingerprint.BlockCount {
			return nil, fmt.Errorf("layer %d out of range", layer)
		}
		if moe && opts.Expert == nil {
			return nil, fmt.Errorf("architecture %s requires --expert for --sample/--all", arch)
		}
		if opts.All {
			if !opts.Yes {
				return nil, fmt.Errorf("--all requires --yes (estimate %d token-steps)", EstimateTokens(ff, 2, len(LadderFractions), max(len(opts.Prompts), len(DefaultPrompts)), max(opts.NumPredict, DefaultNumPredict)))
			}
			out := make([]Candidate, ff)
			for n := 0; n < ff; n++ {
				out[n] = stamp(Candidate{Layer: layer, N: n})
			}
			return out, nil
		}
		sample := opts.Sample
		if sample <= 0 {
			sample = DefaultSample
		}
		if sample > ff {
			sample = ff
		}
		rng := rand.New(rand.NewSource(opts.Seed))
		if opts.Seed == 0 {
			rng = rand.New(rand.NewSource(42))
		}
		perm := rng.Perm(ff)
		out := make([]Candidate, sample)
		for i := 0; i < sample; i++ {
			out[i] = stamp(Candidate{Layer: layer, N: perm[i]})
		}
		return out, nil
	}
	seeds, err := neuroncatalog.MatchingSeedAddresses(opts.Fingerprint)
	if err != nil {
		return nil, err
	}
	if moe {
		return nil, fmt.Errorf("architecture %s has no dense seed catalog; pass --neurons with L.E.N and --expert", opts.Fingerprint.Architecture)
	}
	out := make([]Candidate, 0, len(seeds))
	for _, s := range seeds {
		if !mixed && s.Expert != nil && !kimiK3Shared(arch, s.Expert) {
			return nil, fmt.Errorf("architecture %s does not accept neurons[].expert", arch)
		}
		out = append(out, Candidate{Layer: s.Layer, Expert: s.Expert, N: s.N, Label: s.Label})
	}
	return out, nil
}

func measureCollapse(ctx context.Context, gen Generater, ckpt *CheckpointStore, layer int, expert *int, norms []float32, prompts []string, probe []float32, nChan int, rng *rand.Rand) (float32, error) {
	ff := len(norms)
	if nChan > ff {
		nChan = ff
	}
	chans := make([]int, nChan)
	perm := rng.Perm(ff)
	for i := 0; i < nChan; i++ {
		chans[i] = perm[i]
	}
	means := make([]float64, len(probe))
	for i, L := range probe {
		var rates []float64
		for _, n := range chans {
			raw, err := rawFor(L, norms[n])
			if err != nil {
				return 0, err
			}
			for _, p := range prompts {
				text, _, err := generateCached(ctx, gen, ckpt, CheckpointKey{
					Layer: layer, Expert: expert, N: n, Sign: 1, Length: L, Prompt: p, Kind: "collapse",
				}, p, layer, expert, n, raw)
				if err != nil {
					return 0, err
				}
				rates = append(rates, DistinctNGramRate(text, 4))
			}
		}
		sum := 0.0
		for _, r := range rates {
			sum += r
		}
		if len(rates) > 0 {
			means[i] = sum / float64(len(rates))
		}
	}
	return CollapseLength(probe, means), nil
}

func normsForLayer(opts MapOpts, layer int, expert *int) []float32 {
	if expert != nil {
		if opts.ExpertNorms == nil {
			return nil
		}
		return opts.ExpertNorms[layer][*expert]
	}
	return opts.Norms[layer]
}

func calibrateCandidate(ctx context.Context, gen Generater, opts MapOpts, cand Candidate, collapse float32, pick, held []string, controls int, mintOK bool, rng *rand.Rand) (neuroncatalog.Record, error) {
	norms := normsForLayer(opts, cand.Layer, cand.Expert)
	if len(norms) == 0 {
		return neuroncatalog.Record{}, fmt.Errorf("missing column norms for layer %d", cand.Layer)
	}
	if cand.N < 0 || cand.N >= len(norms) {
		return neuroncatalog.Record{}, fmt.Errorf("n %d out of range for layer %d", cand.N, cand.Layer)
	}
	lengths := CandidateLengths(collapse)
	if len(lengths) == 0 {
		return neuroncatalog.Record{}, fmt.Errorf("no candidate lengths for layer %d", cand.Layer)
	}

	// Baselines once.
	baselines := make([]string, 0, len(held)+len(pick))
	allPrompts := append(append([]string(nil), pick...), held...)
	for _, p := range allPrompts {
		text, _, err := generateCached(ctx, gen, opts.Checkpoint, CheckpointKey{
			Layer: cand.Layer, N: -1, Sign: 0, Length: 0, Prompt: p, Kind: "baseline",
		}, p, -1, nil, -1, 0)
		if err != nil {
			return neuroncatalog.Record{}, err
		}
		baselines = append(baselines, text)
	}
	heldBaselines := baselines[len(pick):]

	controlNs := pickControls(len(norms), cand.N, controls, rng)
	totalHits := 0
	hitsReported := false
	anyDiffers := false

	type signRun struct {
		sign     int
		peakL    float32
		peakRaw  float32
		span     string
		ok       bool
		anyMove  bool
		anyBreak bool
	}
	var best signRun
	for _, sign := range []int{1, -1} {
		results := make([]EvaluateRungResult, len(lengths))
		var anyMove, anyBreak bool
		for i, L := range lengths {
			rawAbs, err := rawFor(L, norms[cand.N])
			if err != nil {
				return neuroncatalog.Record{}, err
			}
			raw := rawAbs * float32(sign)

			heldReplies := make([]string, 0, len(held))
			fluency := make([]float64, 0, len(held))
			for hi, p := range held {
				text, hits, err := generateCached(ctx, gen, opts.Checkpoint, CheckpointKey{
					Layer: cand.Layer, Expert: cand.Expert, N: cand.N, Sign: sign, Length: L, Prompt: p, Kind: "candidate",
				}, p, cand.Layer, cand.Expert, cand.N, raw)
				if err != nil {
					return neuroncatalog.Record{}, err
				}
				if cand.Expert != nil && hits >= 0 {
					hitsReported = true
					totalHits += hits
				}
				if cand.Expert != nil && hi < len(heldBaselines) && text != heldBaselines[hi] {
					anyDiffers = true
				}
				heldReplies = append(heldReplies, text)
				fluency = append(fluency, DistinctNGramRate(text, 4))
			}
			// Also run pick prompts so the checkpoint covers them (span uses held-out only).
			for _, p := range pick {
				text, hits, err := generateCached(ctx, gen, opts.Checkpoint, CheckpointKey{
					Layer: cand.Layer, Expert: cand.Expert, N: cand.N, Sign: sign, Length: L, Prompt: p, Kind: "candidate",
				}, p, cand.Layer, cand.Expert, cand.N, raw)
				if err != nil {
					return neuroncatalog.Record{}, err
				}
				if cand.Expert != nil && hits >= 0 {
					hitsReported = true
					totalHits += hits
				}
				_ = text
			}

			ctrlReplies := make([]string, 0, len(controlNs)*len(held))
			for _, cn := range controlNs {
				crawAbs, err := rawFor(L, norms[cn])
				if err != nil {
					return neuroncatalog.Record{}, err
				}
				craw := crawAbs * float32(sign)
				for _, p := range held {
					text, _, err := generateCached(ctx, gen, opts.Checkpoint, CheckpointKey{
						Layer: cand.Layer, Expert: cand.Expert, N: cn, Sign: sign, Length: L, Prompt: p, Kind: "control",
					}, p, cand.Layer, cand.Expert, cn, craw)
					if err != nil {
						return neuroncatalog.Record{}, err
					}
					ctrlReplies = append(ctrlReplies, text)
				}
			}

			res := EvaluateRung(EvaluateRungInput{
				HeldOutCandidates: heldReplies,
				Baselines:         heldBaselines,
				Controls:          ctrlReplies,
				FluencyRates:      fluency,
				NGram:             3,
			})
			results[i] = res
			if res.Status == StatusMoves {
				anyMove = true
			}
			if res.Status == StatusBreaks {
				anyBreak = true
			}
		}
		peakL, span, ok := PickPeak(lengths, results)
		rawPeak := float32(0)
		if ok {
			r, err := rawFor(peakL, norms[cand.N])
			if err != nil {
				return neuroncatalog.Record{}, err
			}
			rawPeak = r * float32(sign)
		}
		run := signRun{sign: sign, peakL: peakL, peakRaw: rawPeak, span: span, ok: ok, anyMove: anyMove, anyBreak: anyBreak}
		if run.ok && (!best.ok || run.peakL > best.peakL) {
			best = run
			continue
		}
		if !best.ok && best.sign == 0 {
			best = run
		}
	}
	// Prefer the runner hit count. When llama-server omits it, an expert that
	// never moved held-out text is treated as never selected so ClassifyRow
	// cannot mint a false "moves" row.
	if cand.Expert != nil {
		if hitsReported && totalHits == 0 {
			return neuroncatalog.Record{}, ErrExpertNeverSelected
		}
		if !hitsReported && !anyDiffers {
			return neuroncatalog.Record{}, ErrExpertNeverSelected
		}
	}
	if best.sign == 0 {
		best.sign = 1
	}

	status := ClassifyRow(mintOK, best.ok, best.anyBreak, best.anyMove)
	label := cand.Label
	if status == StatusSwitch && label == "" {
		label = best.span
	}
	return neuroncatalog.Record{
		Model:         opts.Model,
		Architecture:  opts.Fingerprint.Architecture,
		BlockCount:    opts.Fingerprint.BlockCount,
		EmbeddingLen:  opts.Fingerprint.EmbeddingLen,
		FeedForward:   opts.Fingerprint.FeedForward,
		Layer:         cand.Layer,
		Expert:        cand.Expert,
		N:             cand.N,
		Sign:          best.sign,
		Label:         label,
		PeakRaw:       best.peakRaw,
		WrittenLength: best.peakL,
		Status:        status,
		Span:          best.span,
		BlobDigest:    strings.TrimSpace(opts.BlobDigest),
	}, nil
}

func generateCached(ctx context.Context, gen Generater, ckpt *CheckpointStore, key CheckpointKey, prompt string, layer int, expert *int, n int, raw float32) (string, int, error) {
	if ckpt != nil {
		if reply, ok := ckpt.Get(key); ok {
			// Checkpointed replies do not store hit counts; treat as unknown.
			return reply, -1, nil
		}
	}
	reply, hits, err := gen.Generate(ctx, prompt, layer, expert, n, raw)
	if err != nil {
		return "", 0, err
	}
	if ckpt != nil {
		_ = ckpt.Put(key, reply)
	}
	return reply, hits, nil
}

func rawFor(written, norm float32) (float32, error) {
	if norm <= 0 || math.IsNaN(float64(norm)) {
		return 0, fmt.Errorf("bad column norm %v", norm)
	}
	return written / norm, nil
}

func pickControls(ff, exclude, n int, rng *rand.Rand) []int {
	if n <= 0 {
		return nil
	}
	if n >= ff-1 {
		n = ff - 1
	}
	out := make([]int, 0, n)
	perm := rng.Perm(ff)
	for _, i := range perm {
		if i == exclude {
			continue
		}
		out = append(out, i)
		if len(out) == n {
			break
		}
	}
	return out
}

func hashPrompts(prompts []string) string {
	h := sha256.New()
	for _, p := range prompts {
		_, _ = h.Write([]byte(p))
		_, _ = h.Write([]byte{0})
	}
	return hex.EncodeToString(h.Sum(nil))[:16]
}

// ParseNeuronList parses "L9.N7601,L9.E3.N1,L9.S.N1" or "9:7601".
func ParseNeuronList(s string) ([]Candidate, error) {
	s = strings.TrimSpace(s)
	if s == "" {
		return nil, nil
	}
	parts := strings.Split(s, ",")
	out := make([]Candidate, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		if strings.Contains(p, ":") && !strings.Contains(strings.ToUpper(p), "L") {
			var layer, n int
			if _, err := fmt.Sscanf(p, "%d:%d", &layer, &n); err != nil {
				return nil, fmt.Errorf("bad neuron %q", p)
			}
			out = append(out, Candidate{Layer: layer, N: n})
			continue
		}
		layer, expert, n, err := api.ParseNeuronAddress(p)
		if err != nil {
			return nil, err
		}
		out = append(out, Candidate{Layer: layer, Expert: expert, N: n})
	}
	return out, nil
}
