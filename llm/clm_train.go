package llm

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand"
	"os"
	"strings"
)

// DecisionsTrainExample is one labeled decision matching the /v1/decisions wire.
type DecisionsTrainExample struct {
	State    any             `json:"state"`
	Question DecisionQuestion `json:"question"`
	Answer   string          `json:"answer"`
}

// DecisionsCompileResult reports holdout accuracy and whether a head was kept.
type DecisionsCompileResult struct {
	Kept          bool    `json:"kept"`
	HeadsPath     string  `json:"heads_path,omitempty"`
	TrainN        int     `json:"train_n"`
	HoldoutN      int     `json:"holdout_n"`
	RawTop1       float64 `json:"raw_top1"`
	HeadTop1      float64 `json:"head_top1"`
	Epochs        int     `json:"epochs"`
	Hidden        int     `json:"hidden"`
	Width         int     `json:"width"`
	Message       string  `json:"message"`
}

// DecisionsCompileOpts controls the closed-set compile trainer.
type DecisionsCompileOpts struct {
	OutPath string
	Width   int // default 128
	Epochs  int // default 20
	LR      float64
	Seed    int64
	Holdout float64 // fraction, default 0.1
}

// LoadDecisionsTrainJSONL reads one DecisionsTrainExample per line.
func LoadDecisionsTrainJSONL(path string) ([]DecisionsTrainExample, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	lines := strings.Split(string(raw), "\n")
	out := make([]DecisionsTrainExample, 0, len(lines))
	for i, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var ex DecisionsTrainExample
		if err := json.Unmarshal([]byte(line), &ex); err != nil {
			return nil, fmt.Errorf("line %d: %w", i+1, err)
		}
		if strings.TrimSpace(ex.Answer) == "" {
			return nil, fmt.Errorf("line %d: answer is required", i+1)
		}
		if strings.TrimSpace(ex.Question.Type) == "" {
			return nil, fmt.Errorf("line %d: question.type is required", i+1)
		}
		out = append(out, ex)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no training examples in %s", path)
	}
	return out, nil
}

type packedDecision struct {
	StateText string
	Keys      []string
	Cands     []string
	Label     int
}

func packTrainExample(ex DecisionsTrainExample) (packedDecision, error) {
	keys, cands, err := clmCandidates(ex.Question)
	if err != nil {
		return packedDecision{}, err
	}
	label := -1
	ans := strings.TrimSpace(ex.Answer)
	for i, k := range keys {
		if k == ans {
			label = i
			break
		}
	}
	if label < 0 {
		return packedDecision{}, fmt.Errorf("answer %q not in criteria keys %v", ans, keys)
	}
	return packedDecision{
		StateText: clmStateText(ex.State, ex.Question.Instructions),
		Keys:      keys,
		Cands:     cands,
		Label:     label,
	}, nil
}

// CollectDecisionTexts returns every state and candidate string CompileDecisionsHeads will score.
func CollectDecisionTexts(examples []DecisionsTrainExample) ([]string, error) {
	seen := map[string]struct{}{}
	var out []string
	for i, ex := range examples {
		p, err := packTrainExample(ex)
		if err != nil {
			return nil, fmt.Errorf("example %d: %w", i, err)
		}
		if _, ok := seen[p.StateText]; !ok {
			seen[p.StateText] = struct{}{}
			out = append(out, p.StateText)
		}
		for _, c := range p.Cands {
			if _, ok := seen[c]; !ok {
				seen[c] = struct{}{}
				out = append(out, c)
			}
		}
	}
	return out, nil
}

// CompileDecisionsHeads trains a narrow dual head on precomputed embeddings.
// embByText maps every state and candidate string to its raw (unnormalized) vector.
// The head is written to opts.OutPath only when holdout top-1 beats raw cosine.
// WHY default LR 0.01: matches the corrected L2 jacobian (I-zzᵀ)/‖pre‖; 0.05 blew
// up on large chat last-token norms and made the keep gate always refuse.
func CompileDecisionsHeads(examples []DecisionsTrainExample, embByText map[string][]float32, opts DecisionsCompileOpts) (DecisionsCompileResult, error) {
	if opts.Width <= 0 {
		opts.Width = 128
	}
	if opts.Epochs <= 0 {
		opts.Epochs = 20
	}
	if opts.LR <= 0 {
		opts.LR = 0.01
	}
	if opts.Holdout <= 0 || opts.Holdout >= 0.5 {
		opts.Holdout = 0.1
	}
	if opts.Seed == 0 {
		opts.Seed = 42
	}
	if strings.TrimSpace(opts.OutPath) == "" {
		return DecisionsCompileResult{}, fmt.Errorf("OutPath is required")
	}

	packed := make([]packedDecision, 0, len(examples))
	for i, ex := range examples {
		p, err := packTrainExample(ex)
		if err != nil {
			return DecisionsCompileResult{}, fmt.Errorf("example %d: %w", i, err)
		}
		if _, ok := embByText[p.StateText]; !ok {
			return DecisionsCompileResult{}, fmt.Errorf("missing embedding for state %q", p.StateText)
		}
		for _, c := range p.Cands {
			if _, ok := embByText[c]; !ok {
				return DecisionsCompileResult{}, fmt.Errorf("missing embedding for candidate %q", c)
			}
		}
		packed = append(packed, p)
	}

	hidden := len(embByText[packed[0].StateText])
	if hidden == 0 {
		return DecisionsCompileResult{}, fmt.Errorf("empty embedding")
	}

	rng := rand.New(rand.NewSource(opts.Seed))
	res := DecisionsCompileResult{
		Epochs: opts.Epochs,
		Hidden: hidden,
		Width:  opts.Width,
	}
	// A kept head must beat raw cosine on a true holdout. Scoring the training
	// set would keep an overfit head from a tiny file.
	if len(packed) < 2 {
		res.TrainN = len(packed)
		res.Message = "kept raw cosine: need at least 2 labeled decisions for a holdout gate"
		return res, nil
	}
	order := rng.Perm(len(packed))
	holdN := int(math.Round(float64(len(packed)) * opts.Holdout))
	if holdN < 1 {
		holdN = 1
	}
	if holdN >= len(packed) {
		holdN = len(packed) - 1
	}
	holdIdx := map[int]bool{}
	for i := 0; i < holdN; i++ {
		holdIdx[order[i]] = true
	}
	var train, hold []packedDecision
	for i, p := range packed {
		if holdIdx[i] {
			hold = append(hold, p)
		} else {
			train = append(train, p)
		}
	}
	res.TrainN = len(train)
	res.HoldoutN = len(hold)
	if len(hold) == 0 || len(train) == 0 {
		res.Message = "kept raw cosine: need at least one train and one holdout example"
		return res, nil
	}

	rawAcc := top1Accuracy(hold, embByText, nil, 1)
	heads := newNarrowCLMHeads(hidden, opts.Width, rng)
	trainNarrowHeads(heads, train, embByText, opts.Epochs, opts.LR, rng)
	headAcc := top1Accuracy(hold, embByText, heads, heads.Scale)
	res.RawTop1 = rawAcc
	res.HeadTop1 = headAcc
	if headAcc > rawAcc+1e-9 {
		if err := WriteCLMHeadsGGUF(opts.OutPath, heads); err != nil {
			return res, err
		}
		res.Kept = true
		res.HeadsPath = opts.OutPath
		res.Message = fmt.Sprintf("kept head: holdout top-1 %.3f > raw %.3f", headAcc, rawAcc)
		return res, nil
	}
	res.Message = fmt.Sprintf("kept raw cosine: holdout top-1 head %.3f <= raw %.3f", headAcc, rawAcc)
	return res, nil
}

func newNarrowCLMHeads(hidden, width int, rng *rand.Rand) *CLMHeads {
	h := &CLMHeads{
		Hidden: hidden,
		Width:  width,
		Depth:  2,
		Proj:   width,
		Act:    "none",
		LN:     false,
		Resid:  false,
		Scale:  1,
	}
	h.state = clmMLP{
		inp: randLinear(hidden, width, rng),
		out: randLinear(width, width, rng),
	}
	h.action = clmMLP{
		inp: randLinear(hidden, width, rng),
		out: randLinear(width, width, rng),
	}
	return h
}

func randLinear(in, out int, rng *rand.Rand) clmLinear {
	scale := float32(math.Sqrt(2 / float64(in)))
	w := make([]float32, out*in)
	b := make([]float32, out)
	for i := range w {
		w[i] = float32(rng.NormFloat64()) * scale
	}
	return clmLinear{out: out, in: in, w: w, b: b}
}

func trainNarrowHeads(h *CLMHeads, train []packedDecision, embByText map[string][]float32, epochs int, lr float64, rng *rand.Rand) {
	logitScale := float32(0) // scale = exp(0) = 1
	for epoch := 0; epoch < epochs; epoch++ {
		order := rng.Perm(len(train))
		for _, ti := range order {
			p := train[ti]
			sEmb := append([]float32(nil), embByText[p.StateText]...)
			cEmbs := make([][]float32, len(p.Cands))
			for j, c := range p.Cands {
				cEmbs[j] = append([]float32(nil), embByText[c]...)
			}
			zs, zsCache := projectTrain(h.state, sEmb, h.Act)
			za := make([][]float32, len(cEmbs))
			zaCaches := make([]projCache, len(cEmbs))
			for j := range cEmbs {
				za[j], zaCaches[j] = projectTrain(h.action, cEmbs[j], h.Act)
			}
			scale := float32(math.Exp(float64(logitScale)))
			if scale > 100 {
				scale = 100
			}
			logits := make([]float64, len(za))
			for j := range za {
				logits[j] = float64(scale * clmDot(zs, za[j]))
			}
			probs := clmSoftmax(logits)
			// dL/dlogit
			dLogits := make([]float64, len(probs))
			for j := range probs {
				dLogits[j] = probs[j]
			}
			dLogits[p.Label] -= 1

			dZs := make([]float32, len(zs))
			dZa := make([][]float32, len(za))
			for j := range za {
				dZa[j] = make([]float32, len(za[j]))
			}
			var dScale float64
			for j := range za {
				g := float32(dLogits[j])
				dScale += float64(g) * float64(clmDot(zs, za[j]))
				for k := range zs {
					dZs[k] += g * scale * za[j][k]
					dZa[j][k] += g * scale * zs[k]
				}
			}
			// z = pre / ||pre|| → dz/d(pre) = (I - zzᵀ) / ||pre||
			dZs = l2NormGrad(zs, zsCache.preNorm, dZs)
			for j := range za {
				dZa[j] = l2NormGrad(za[j], zaCaches[j].preNorm, dZa[j])
			}

			backpropMLP(&h.state, zsCache, dZs, float32(lr))
			for j := range za {
				backpropMLP(&h.action, zaCaches[j], dZa[j], float32(lr))
			}
			if scale < 100 {
				logitScale -= float32(lr * dScale * float64(scale)) // d(exp)/d(ls)=scale
			}
		}
	}
	scale := float32(math.Exp(float64(logitScale)))
	if scale > 100 {
		scale = 100
	}
	if scale < 1e-3 {
		scale = 1e-3
	}
	h.Scale = scale
}

type projCache struct {
	x       []float32
	h1      []float32
	preNorm []float32 // MLP output before L2 normalize
	out     []float32 // unit vector
}

func projectTrain(m clmMLP, x []float32, act string) ([]float32, projCache) {
	h1 := m.inp.forwardBatch([][]float32{x})[0]
	clmActivate(h1, act)
	pre := m.out.forwardBatch([][]float32{h1})[0]
	preCopy := append([]float32(nil), pre...)
	out := append([]float32(nil), pre...)
	clmL2Normalize(out)
	return out, projCache{x: x, h1: append([]float32(nil), h1...), preNorm: preCopy, out: out}
}

func l2NormGrad(y, pre, dy []float32) []float32 {
	// WHY /||pre||: forward is y = pre/‖pre‖. Dropping the scale factor (early bug)
	// left grads too large for chat last-token norms and broke compile.
	// y = pre / ||pre||; dy/d(pre) = (I - yyᵀ) / ||pre||
	var n2 float64
	for _, v := range pre {
		n2 += float64(v) * float64(v)
	}
	n := math.Sqrt(n2)
	if n < 1e-12 {
		return make([]float32, len(dy))
	}
	inv := float32(1 / n)
	dot := clmDot(y, dy)
	out := make([]float32, len(dy))
	for i := range dy {
		out[i] = (dy[i] - y[i]*dot) * inv
	}
	return out
}

func backpropMLP(m *clmMLP, cache projCache, dOut []float32, lr float32) {
	// out = W2 h1 + b2; d h1 = W2^T dOut
	dH1 := make([]float32, m.out.in)
	for o := 0; o < m.out.out; o++ {
		g := dOut[o]
		m.out.b[o] -= lr * g
		row := m.out.w[o*m.out.in : (o+1)*m.out.in]
		for i := 0; i < m.out.in; i++ {
			dH1[i] += g * row[i]
			row[i] -= lr * g * cache.h1[i]
		}
	}
	// inp = W1 x + b1 (act=none)
	for o := 0; o < m.inp.out; o++ {
		g := dH1[o]
		m.inp.b[o] -= lr * g
		row := m.inp.w[o*m.inp.in : (o+1)*m.inp.in]
		for i := 0; i < m.inp.in; i++ {
			row[i] -= lr * g * cache.x[i]
		}
	}
}

func top1Accuracy(exs []packedDecision, embByText map[string][]float32, heads *CLMHeads, scale float32) float64 {
	if len(exs) == 0 {
		return 0
	}
	correct := 0
	for _, p := range exs {
		s := append([]float32(nil), embByText[p.StateText]...)
		cands := make([][]float32, len(p.Cands))
		for j, c := range p.Cands {
			cands[j] = append([]float32(nil), embByText[c]...)
		}
		var zs []float32
		var za [][]float32
		if heads != nil {
			zs = heads.ProjectStates([][]float32{s})[0]
			za = heads.ProjectActions(cands)
		} else {
			clmL2Normalize(s)
			zs = s
			za = make([][]float32, len(cands))
			for j := range cands {
				clmL2Normalize(cands[j])
				za[j] = cands[j]
			}
			scale = 1
		}
		best := 0
		bestScore := float32(math.Inf(-1))
		for j := range za {
			sc := scale * clmDot(zs, za[j])
			if sc > bestScore {
				bestScore = sc
				best = j
			}
		}
		if best == p.Label {
			correct++
		}
	}
	return float64(correct) / float64(len(exs))
}
