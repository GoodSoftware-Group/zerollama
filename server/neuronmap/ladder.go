package neuronmap

import "sort"

// CollapseLength finds the smallest written length in ascending `lengths`
// whose mean fluency across samples is below CollapseCut. If none collapse,
// returns the largest length (caller treats it as the ceiling).
func CollapseLength(lengths []float32, meanFluency []float64) float32 {
	if len(lengths) == 0 || len(lengths) != len(meanFluency) {
		return 0
	}
	type pair struct {
		l float32
		f float64
	}
	pairs := make([]pair, len(lengths))
	for i := range lengths {
		pairs[i] = pair{lengths[i], meanFluency[i]}
	}
	sort.Slice(pairs, func(i, j int) bool { return pairs[i].l < pairs[j].l })
	for _, p := range pairs {
		if p.f < CollapseCut {
			return p.l
		}
	}
	return pairs[len(pairs)-1].l
}

// CandidateLengths returns collapse * LadderFractions (positive lengths).
func CandidateLengths(collapse float32) []float32 {
	if collapse <= 0 {
		return nil
	}
	out := make([]float32, 0, len(LadderFractions))
	for _, f := range LadderFractions {
		out = append(out, collapse*f)
	}
	return out
}

// DefaultCollapseProbeLengths is a coarse absolute residual ladder used before
// the layer's collapse length is known. Units are residual L2 length.
var DefaultCollapseProbeLengths = []float32{2, 4, 8, 16, 32, 64}
