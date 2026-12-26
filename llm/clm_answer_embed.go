package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// CLMEmbedder produces one embedding vector per input string.
// LlamaServer.Embedding satisfies this for a single string; batch helpers call it per text.
type CLMEmbedder interface {
	Embedding(ctx context.Context, input string) ([]float32, int, error)
}

// CLMAnswerFromEmbeddings scores a decisions request from last-token vectors of
// the scheduled text model. When headsPath is set, projects through CLM heads;
// otherwise scores cosine with scale 1 (raw path for any-model Decider).
// WHY scale 1 on raw: chat last-token cosines are already tight; CLM's served
// scale ~100 is for a trained space and invents confidence on untrained vectors.
func CLMAnswerFromEmbeddings(ctx context.Context, emb CLMEmbedder, headsPath string, req DecisionsRequest, temperature float64) (DecisionsResponse, error) {
	if emb == nil {
		return DecisionsResponse{}, fmt.Errorf("nil embedder")
	}
	if temperature <= 0 || temperature > 100 {
		temperature = 1
	}
	pairs, ids, err := clmBuildPairs(req.State, req.Questions)
	if err != nil {
		return DecisionsResponse{}, err
	}
	stateTexts := make([]string, 0, len(ids))
	candTexts := make([]string, 0)
	for _, id := range ids {
		p := pairs[id]
		stateTexts = append(stateTexts, p.StateText)
		candTexts = append(candTexts, p.Cands...)
	}
	all := append(append([]string{}, stateTexts...), candTexts...)
	embs, tokens, err := clmEmbedViaRunner(ctx, emb, all)
	if err != nil {
		return DecisionsResponse{}, err
	}

	var (
		zq    [][]float32
		za    [][]float32
		scale float32 = 1
	)
	headsPath = strings.TrimSpace(headsPath)
	if headsPath != "" {
		heads, err := LoadCLMHeads(headsPath)
		if err != nil {
			return DecisionsResponse{}, err
		}
		for _, e := range embs {
			if len(e) != heads.Hidden {
				return DecisionsResponse{}, fmt.Errorf("embedding dim %d != clm.hidden_size %d", len(e), heads.Hidden)
			}
		}
		zq = heads.ProjectStates(embs[:len(stateTexts)])
		za = heads.ProjectActions(embs[len(stateTexts):])
		scale = heads.Scale
	} else {
		zq = make([][]float32, len(stateTexts))
		za = make([][]float32, len(candTexts))
		for i, e := range embs[:len(stateTexts)] {
			row := append([]float32(nil), e...)
			clmL2Normalize(row)
			zq[i] = row
		}
		for i, e := range embs[len(stateTexts):] {
			row := append([]float32(nil), e...)
			clmL2Normalize(row)
			za[i] = row
		}
	}

	answers := make(map[string]json.RawMessage, len(ids))
	k := 0
	for i, id := range ids {
		p := pairs[id]
		n := len(p.Cands)
		logits := make([]float64, n)
		for j := 0; j < n; j++ {
			logits[j] = float64(scale*clmDot(za[k+j], zq[i])) / temperature
		}
		k += n
		raw, err := clmAnswerFromLogits(req.Questions[id], p.Keys, logits)
		if err != nil {
			return DecisionsResponse{}, fmt.Errorf("question %q: %w", id, err)
		}
		answers[id] = raw
	}
	model := req.Model
	if model == "" {
		model = "decisions"
	}
	return DecisionsResponse{
		Model:   model,
		Answers: answers,
		Usage: struct {
			InputTokens  int `json:"input_tokens"`
			OutputTokens int `json:"output_tokens"`
		}{InputTokens: tokens, OutputTokens: 0},
	}, nil
}

func clmEmbedViaRunner(ctx context.Context, emb CLMEmbedder, inputs []string) ([][]float32, int, error) {
	out := make([][]float32, len(inputs))
	total := 0
	for i, s := range inputs {
		v, n, err := emb.Embedding(ctx, s)
		if err != nil {
			return nil, 0, fmt.Errorf("embed %d: %w", i, err)
		}
		out[i] = v
		total += n
	}
	return out, total, nil
}
