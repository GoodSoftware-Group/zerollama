package llm

import (
	"encoding/json"
	"math"
	"math/rand"
	"path/filepath"
	"strconv"
	"testing"
)

func TestCompileDecisionsHeadsRoundTrip(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	hidden := 16
	billText := "Charges and refunds"
	techText := "Bugs and crashes"
	emb := map[string][]float32{
		billText: func() []float32 { v := randVec(hidden, rng); v[0] = 3; return v }(),
		techText: func() []float32 { v := randVec(hidden, rng); v[1] = 3; return v }(),
	}
	examples := make([]DecisionsTrainExample, 0, 40)
	for i := 0; i < 40; i++ {
		billing := i%2 == 0
		stateKey := "state-" + strconv.Itoa(i)
		state := randVec(hidden, rng)
		if billing {
			state[0] = 3
		} else {
			state[1] = 3
		}
		emb[stateKey] = state
		ans := "billing"
		if !billing {
			ans = "technical"
		}
		examples = append(examples, DecisionsTrainExample{
			State: stateKey,
			Question: DecisionQuestion{
				Type:         "choice",
				Instructions: "",
				Criteria:     json.RawMessage(`{"billing":"Charges and refunds","technical":"Bugs and crashes"}`),
			},
			Answer: ans,
		})
	}

	out := filepath.Join(t.TempDir(), "heads.gguf")
	res, err := CompileDecisionsHeads(examples, emb, DecisionsCompileOpts{
		OutPath: out,
		Width:   8,
		Epochs:  50,
		LR:      0.1,
		Seed:    7,
		Holdout: 0.2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.HoldoutN == 0 {
		t.Fatal("expected holdout")
	}
	if res.RawTop1 < 0.8 {
		t.Fatalf("raw should be strong on this geometry, got %.3f", res.RawTop1)
	}
	if res.Kept {
		h, err := LoadCLMHeads(out)
		if err != nil {
			t.Fatal(err)
		}
		if h.Hidden != hidden || h.Width != 8 || h.Proj != 8 || h.Depth != 2 {
			t.Fatalf("meta %+v", h)
		}
		if math.IsNaN(float64(h.Scale)) || h.Scale <= 0 {
			t.Fatalf("scale %v", h.Scale)
		}
		InvalidateCLMHeads(out)
	}
}

func TestCompileDecisionsHeadsNeedsHoldout(t *testing.T) {
	emb := map[string][]float32{
		"s":     {1, 0, 0, 0},
		"Charges and refunds": {1, 0, 0, 0},
		"Bugs and crashes":    {0, 1, 0, 0},
	}
	ex := []DecisionsTrainExample{{
		State: "s",
		Question: DecisionQuestion{
			Type:     "choice",
			Criteria: json.RawMessage(`{"billing":"Charges and refunds","technical":"Bugs and crashes"}`),
		},
		Answer: "billing",
	}}
	res, err := CompileDecisionsHeads(ex, emb, DecisionsCompileOpts{
		OutPath: filepath.Join(t.TempDir(), "heads.gguf"),
		Width:   4,
		Epochs:  2,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Kept {
		t.Fatal("single example must not keep a head")
	}
}

func randVec(n int, rng *rand.Rand) []float32 {
	v := make([]float32, n)
	for i := range v {
		v[i] = float32(rng.NormFloat64()) * 0.05
	}
	return v
}
