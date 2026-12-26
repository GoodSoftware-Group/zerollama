package mlxrunner

import (
	"encoding/json"
	"testing"
)

func TestCompletionRequestTokensJSON(t *testing.T) {
	raw := `{"prompt":"hi","tokens":[1,2,3],"options":{}}`
	var req CompletionRequest
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Tokens) != 3 || req.Tokens[0] != 1 {
		t.Fatalf("tokens = %v", req.Tokens)
	}
	raw = `{"prompt":"hi","tokens":[1,2,3],"prompt_stable_len":2,"options":{}}`
	if err := json.Unmarshal([]byte(raw), &req); err != nil {
		t.Fatal(err)
	}
	if req.PromptStableLen != 2 {
		t.Fatalf("prompt_stable_len = %d", req.PromptStableLen)
	}
}

func TestShiftPromptStableLen(t *testing.T) {
	if got := shiftPromptStableLen(90, 0, 100); got != 90 {
		t.Fatalf("undropped = %d", got)
	}
	if got := shiftPromptStableLen(65950, 1000, 64975); got != 64950 {
		t.Fatalf("shifted = %d", got)
	}
	if got := shiftPromptStableLen(40, 100, 50); got != 0 {
		t.Fatalf("boundary in the dropped head = %d", got)
	}
	if got := shiftPromptStableLen(200, 10, 50); got != 0 {
		t.Fatalf("boundary past the kept slice = %d", got)
	}
}
