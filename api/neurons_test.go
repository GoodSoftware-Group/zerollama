package api

import (
	"testing"
)

func TestParseNeuronPushes(t *testing.T) {
	raw16 := float32(16)
	got, err := ParseNeuronPushes([]any{
		map[string]any{"layer": float64(9), "n": float64(7601), "raw": float64(16)},
		map[string]any{"id": "L5.N5224"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("len=%d", len(got))
	}
	if got[0].Layer == nil || *got[0].Layer != 9 || got[0].N == nil || *got[0].N != 7601 {
		t.Fatalf("%+v", got[0])
	}
	if got[0].Raw == nil || *got[0].Raw != raw16 {
		t.Fatalf("raw=%v", got[0].Raw)
	}
	if got[1].ID != "L5.N5224" {
		t.Fatalf("id=%q", got[1].ID)
	}

	if _, err := ParseNeuronPushes([]any{map[string]any{"layer": 1, "n": 2, "raw": 1, "dose": 0.5}}); err == nil {
		t.Fatal("expected raw+dose conflict")
	}
	if _, err := ParseNeuronPushes([]any{map[string]any{"layer": 1.5, "n": 2, "raw": 1}}); err == nil {
		t.Fatal("expected non-integer layer error")
	}
	many := make([]any, MaxNeuronPushes+1)
	for i := range many {
		many[i] = map[string]any{"layer": i, "n": 0, "raw": 1}
	}
	if _, err := ParseNeuronPushes(many); err == nil {
		t.Fatal("expected max entries error")
	}
	dropped, err := ParseNeuronPushes([]any{map[string]any{"layer": 1, "n": 2, "raw": 0}})
	if err != nil {
		t.Fatal(err)
	}
	if len(dropped) != 0 {
		t.Fatalf("raw 0 should drop: %+v", dropped)
	}
}

func TestParseNeuronPushesDoseAndMul(t *testing.T) {
	got, err := ParseNeuronPushes([]any{
		map[string]any{"layer": 1, "n": 2, "dose": 0.5, "dose_unit": "length"},
		map[string]any{"layer": 1, "n": 3, "mode": "mul", "dose": 0},
		map[string]any{"layer": 1, "n": 4, "mode": "mul", "dose": 1},
		map[string]any{"layer": 1, "n": 5, "dose": 0},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("want dose+mul0 kept, mul1 and dose0 dropped; got %d: %+v", len(got), got)
	}
	if got[0].Dose == nil || *got[0].Dose != 0.5 || got[0].DoseUnit != DoseUnitLength {
		t.Fatalf("dose entry: %+v", got[0])
	}
	if got[1].Mode != NeuronModeMul || got[1].Dose == nil || *got[1].Dose != 0 {
		t.Fatalf("mul0: %+v", got[1])
	}
	if _, err := ParseNeuronPushes([]any{map[string]any{"layer": 1, "n": 2, "mode": "mul"}}); err == nil {
		t.Fatal("mul without dose")
	}
	if _, err := ParseNeuronPushes([]any{map[string]any{"layer": 1, "n": 2, "dose": 1, "dose_unit": "nope"}}); err == nil {
		t.Fatal("bad dose_unit")
	}
}

func TestFromMapNeurons(t *testing.T) {
	var opts Options
	err := opts.FromMap(map[string]any{
		"neurons": []any{
			map[string]any{"layer": float64(9), "n": float64(7601), "raw": float64(16)},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(opts.Neurons) != 1 || opts.Neurons[0].Layer == nil || *opts.Neurons[0].Layer != 9 {
		t.Fatalf("%+v", opts.Neurons)
	}
}

func TestNeuronSteerHash(t *testing.T) {
	a := []NeuronPush{{Layer: 9, N: 7601, Raw: 16}, {Layer: 5, N: 1, Raw: -8}}
	b := []NeuronPush{{Layer: 5, N: 1, Raw: -8}, {Layer: 9, N: 7601, Raw: 16}}
	if NeuronSteerHash(a) != NeuronSteerHash(b) {
		t.Fatal("order should not matter")
	}
	if NeuronSteerHash(a) == NeuronSteerHash([]NeuronPush{{Layer: 9, N: 7601, Raw: 8}}) {
		t.Fatal("different raw should differ")
	}
	if NeuronSteerHash(nil) != 0 || NeuronSteerHash([]NeuronPush{{Layer: 1, N: 1, Raw: 0}}) != 0 {
		t.Fatal("empty / zero raw hash")
	}
	denseHash := NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 16}})
	e0 := 0
	e3, e4 := 3, 4
	if NeuronSteerHash([]NeuronPush{{Layer: 9, Expert: &e0, N: 1, Raw: 16}}) == denseHash {
		t.Fatal("expert 0 must differ from dense")
	}
	if NeuronSteerHash([]NeuronPush{{Layer: 9, Expert: &e3, N: 1, Raw: 16}}) ==
		NeuronSteerHash([]NeuronPush{{Layer: 9, Expert: &e4, N: 1, Raw: 16}}) {
		t.Fatal("different experts must differ")
	}
	mul0 := NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 0, Mode: NeuronModeMul}})
	if mul0 == 0 {
		t.Fatal("mul factor 0 must not hash as empty")
	}
	if NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 2, Mode: NeuronModeMul}}) ==
		NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 2}}) {
		t.Fatal("mul-2 must differ from add-raw-2")
	}
	length := NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 3, DoseUnit: DoseUnitLength}})
	residual := NeuronSteerHash([]NeuronPush{{Layer: 9, N: 1, Raw: 3, DoseUnit: DoseUnitResidual}})
	if length != residual {
		t.Fatal("dose_unit must not affect hash when raw matches")
	}
}

func TestParseNeuronID(t *testing.T) {
	l, n, err := ParseNeuronID("L9.N7601")
	if err != nil || l != 9 || n != 7601 {
		t.Fatalf("%d %d %v", l, n, err)
	}
	if _, _, err := ParseNeuronID("pirate"); err == nil {
		t.Fatal("expected error")
	}
	if _, _, err := ParseNeuronID("L9.E0.N1"); err == nil {
		t.Fatal("ParseNeuronID must refuse expert addresses")
	}
}

func TestParseNeuronAddress(t *testing.T) {
	l, e, n, err := ParseNeuronAddress("L9.E0.N1")
	if err != nil || l != 9 || e == nil || *e != 0 || n != 1 {
		t.Fatalf("%d %v %d %v", l, e, n, err)
	}
	l, e, n, err = ParseNeuronAddress("L9.S.N7601")
	if err != nil || l != 9 || e == nil || *e != ExpertShared || n != 7601 {
		t.Fatalf("%d %v %d %v", l, e, n, err)
	}
	l, e, n, err = ParseNeuronAddress("L9.N7601")
	if err != nil || l != 9 || e != nil || n != 7601 {
		t.Fatalf("dense %d %v %d %v", l, e, n, err)
	}
	if FormatNeuronAddress(9, &e0fix, 1) != "L9.E0.N1" {
		t.Fatalf("format e0: %s", FormatNeuronAddress(9, &e0fix, 1))
	}
	shared := ExpertShared
	if FormatNeuronAddress(9, &shared, 1) != "L9.S.N1" {
		t.Fatal("format shared")
	}
}

var e0fix = 0
