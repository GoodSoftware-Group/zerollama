package neuronmap

// Status values written into the catalog JSON.
const (
	StatusSwitch = "switch"
	StatusMoves  = "moves"
	StatusBreaks = "breaks"
)

// Minimums required before a row may be promoted to StatusSwitch.
const (
	MinPrompts  = 8
	MinHeldOut  = 2
	MinControls = 8
)

// LadderFractions of a layer's collapse written-length used as candidate rungs.
var LadderFractions = []float32{0.25, 0.5, 0.75}

// CanMintSwitch reports whether the measurement budget is large enough to claim a switch.
func CanMintSwitch(numPrompts, numHeldOut, numControls int) bool {
	return numPrompts >= MinPrompts && numHeldOut >= MinHeldOut && numControls >= MinControls
}

// SplitHeldOut puts the last heldOutCount prompts in the held-out slice.
func SplitHeldOut(prompts []string, heldOutCount int) (pick, held []string) {
	if heldOutCount < 0 {
		heldOutCount = 0
	}
	if heldOutCount > len(prompts) {
		heldOutCount = len(prompts)
	}
	if heldOutCount == 0 {
		return append([]string(nil), prompts...), nil
	}
	cut := len(prompts) - heldOutCount
	return append([]string(nil), prompts[:cut]...), append([]string(nil), prompts[cut:]...)
}

// EvaluateRung classifies one (sign, written-length) measurement.
type EvaluateRungInput struct {
	HeldOutCandidates []string
	Baselines         []string
	Controls          []string
	FluencyRates      []float64 // per held-out candidate reply
	NGram             int
}

// EvaluateRungResult is the gate outcome for one rung.
type EvaluateRungResult struct {
	Span     string
	Fluent   bool
	Status   string // switch candidate at this rung, or moves/breaks
	MeanRate float64
}

// EvaluateRung applies the span + fluency gate to one rung.
func EvaluateRung(in EvaluateRungInput) EvaluateRungResult {
	n := in.NGram
	if n <= 0 {
		n = 3
	}
	mean := 0.0
	if len(in.FluencyRates) > 0 {
		for _, r := range in.FluencyRates {
			mean += r
		}
		mean /= float64(len(in.FluencyRates))
	}
	fluent := mean >= CollapseCut
	span := SharedSpan(in.HeldOutCandidates, in.Baselines, in.Controls, n)
	out := EvaluateRungResult{Span: span, Fluent: fluent, MeanRate: mean}
	if !fluent {
		out.Status = StatusBreaks
		return out
	}
	if span == "" {
		out.Status = StatusMoves
		return out
	}
	out.Status = StatusSwitch
	return out
}

// PickPeak chooses the largest written length that still qualifies as a switch.
// lengths and results must be aligned and lengths sorted ascending.
func PickPeak(lengths []float32, results []EvaluateRungResult) (peakLength float32, span string, ok bool) {
	for i := len(lengths) - 1; i >= 0; i-- {
		if results[i].Status == StatusSwitch && results[i].Fluent && results[i].Span != "" {
			return lengths[i], results[i].Span, true
		}
	}
	return 0, "", false
}

// ClassifyRow picks the catalog status when a peak switch was or was not found.
func ClassifyRow(mintOK, foundSwitch bool, anyBreak, anyMove bool) string {
	if mintOK && foundSwitch {
		return StatusSwitch
	}
	if anyBreak && !anyMove && !foundSwitch {
		return StatusBreaks
	}
	return StatusMoves
}
