package model

import "testing"

func TestParseObservePolicy(t *testing.T) {
	if ParseObservePolicy("").Enabled || ParseObservePolicy("0").Enabled || ParseObservePolicy("off").Enabled {
		t.Fatal("expected off")
	}
	p := ParseObservePolicy("1")
	if !p.Enabled || p.Layers != nil {
		t.Fatalf("%+v", p)
	}
	p = ParseObservePolicy("9,10,L11")
	if !p.Enabled || len(p.Layers) != 3 || p.Layers[2] != 11 {
		t.Fatalf("%+v", p)
	}
}

func TestPrefillRowIndices(t *testing.T) {
	if PrefillRowIndices(0) != nil {
		t.Fatal("empty")
	}
	got := PrefillRowIndices(1)
	if len(got) != 1 || got[0] != 0 {
		t.Fatalf("%v", got)
	}
	got = PrefillRowIndices(100)
	if len(got) != ObserveMaxRows || got[0] != 0 || got[len(got)-1] != 99 {
		t.Fatalf("%v", got)
	}
}

func TestNextRotateLayer(t *testing.T) {
	var c uint64
	l0, _ := NextRotateLayer(&c, 3, nil)
	l1, _ := NextRotateLayer(&c, 3, nil)
	l2, _ := NextRotateLayer(&c, 3, nil)
	l3, _ := NextRotateLayer(&c, 3, nil)
	if l0 != 0 || l1 != 1 || l2 != 2 || l3 != 0 {
		t.Fatalf("%d %d %d %d", l0, l1, l2, l3)
	}
	c = 0
	a, _ := NextRotateLayer(&c, 36, []int{9, 10})
	b, _ := NextRotateLayer(&c, 36, []int{9, 10})
	if a != 9 || b != 10 {
		t.Fatalf("%d %d", a, b)
	}
}

func TestCopyBudgetOK(t *testing.T) {
	if !CopyBudgetOK(12288) {
		t.Fatal("8*12288*4 should fit")
	}
	if CopyBudgetOK(1 << 20) {
		t.Fatal("huge ff should not fit")
	}
}
