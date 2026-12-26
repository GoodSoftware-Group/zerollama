package llm

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
)

type mockCLMEmbedder struct {
	fn func(string) []float32
}

func (m mockCLMEmbedder) Embedding(_ context.Context, input string) ([]float32, int, error) {
	return m.fn(input), 1, nil
}

func TestCLMAnswerFromEmbeddingsRawCosine(t *testing.T) {
	emb := mockCLMEmbedder{
		fn: func(s string) []float32 {
			switch {
			case strings.Contains(s, "Charges"):
				return []float32{1, 0, 0, 0}
			case strings.Contains(s, "Bugs"):
				return []float32{0, 1, 0, 0}
			default:
				return []float32{0.9, 0.1, 0, 0}
			}
		},
	}
	resp, err := CLMAnswerFromEmbeddings(context.Background(), emb, "", DecisionsRequest{
		Model: "qwen-test",
		State: "charged twice",
		Questions: map[string]DecisionQuestion{
			"dept": {
				Type:         "choice",
				Instructions: "Which team?",
				Criteria:     json.RawMessage(`{"billing":"Charges and refunds","technical":"Bugs"}`),
			},
		},
	}, 1)
	if err != nil {
		t.Fatal(err)
	}
	var ans struct {
		Choice string `json:"choice"`
	}
	if err := json.Unmarshal(resp.Answers["dept"], &ans); err != nil {
		t.Fatal(err)
	}
	if ans.Choice != "billing" {
		t.Fatalf("got %q want billing", ans.Choice)
	}
}
