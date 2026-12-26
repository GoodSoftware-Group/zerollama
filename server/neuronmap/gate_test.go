package neuronmap

import (
	"math"
	"testing"
)

func TestDistinctNGramRate(t *testing.T) {
	ok := DistinctNGramRate("the cat sat on the mat near the door", 4)
	if ok < 0.9 {
		t.Fatalf("fluent text rate=%v", ok)
	}
	bad := DistinctNGramRate("no no no no no no no no no no no no", 4)
	if bad > 0.5 {
		t.Fatalf("collapsed text rate=%v", bad)
	}
}

func TestSharedSpanGate(t *testing.T) {
	span := SharedSpan(
		[]string{
			"Ahoy matey I be a pirate of the seas",
			"Ahoy matey I sail with a pirate crew",
		},
		[]string{"I am Qwen a large language model"},
		[]string{"Hello there friend how are you"},
		3,
	)
	if span == "" {
		t.Fatal("expected shared span")
	}
	if SharedSpan(
		[]string{"I am Qwen a large language model"},
		[]string{"I am Qwen a large language model"},
		nil,
		3,
	) != "" {
		t.Fatal("baseline overlap must not count")
	}
}

func TestEvaluateAndPickPeak(t *testing.T) {
	rungOK := EvaluateRung(EvaluateRungInput{
		HeldOutCandidates: []string{
			"ahoy matey pirate ship sails west",
			"ahoy matey pirate crew is ready",
		},
		Baselines: []string{"I am an assistant from the cloud"},
		Controls:  []string{"random talk about weather today"},
		FluencyRates: []float64{0.95, 0.92},
		NGram:     3,
	})
	if rungOK.Status != StatusSwitch || rungOK.Span == "" {
		t.Fatalf("%+v", rungOK)
	}
	rungBreak := EvaluateRung(EvaluateRungInput{
		HeldOutCandidates: []string{"aaaa aaaa aaaa aaaa aaaa aaaa aaaa"},
		Baselines:         []string{"baseline"},
		Controls:          []string{"control"},
		FluencyRates:      []float64{0.1},
		NGram:             3,
	})
	if rungBreak.Status != StatusBreaks {
		t.Fatalf("%+v", rungBreak)
	}

	lengths := []float32{4, 8, 16}
	results := []EvaluateRungResult{
		{Status: StatusSwitch, Span: "a b c", Fluent: true},
		{Status: StatusSwitch, Span: "a b c", Fluent: true},
		{Status: StatusBreaks, Fluent: false},
	}
	peak, span, ok := PickPeak(lengths, results)
	if !ok || peak != 8 || span != "a b c" {
		t.Fatalf("peak=%v span=%q ok=%v", peak, span, ok)
	}
}

func TestCollapseLength(t *testing.T) {
	got := CollapseLength([]float32{4, 8, 16, 32}, []float64{0.95, 0.9, 0.5, 0.2})
	if math.Abs(float64(got-16)) > 1e-5 {
		t.Fatalf("got %v", got)
	}
}

func TestCanMintSwitch(t *testing.T) {
	if CanMintSwitch(4, 2, 8) {
		t.Fatal("4 prompts must not mint")
	}
	if !CanMintSwitch(8, 2, 8) {
		t.Fatal("expected mint ok")
	}
}
