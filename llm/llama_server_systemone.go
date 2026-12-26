package llm

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"

	"github.com/ollama/ollama/api"
)

// SystemOneClient posts high-level {state, questions} to llama-server /v1/systemone.
// Tip clef2 (and related joint-head models) expose this wire instead of the
// compile→/embedding score_fields path used for older System One runners.
type SystemOneClient interface {
	SystemOneDecisions(ctx context.Context, req DecisionsRequest) (DecisionsResponse, error)
}

// SystemOneDecisions implements SystemOneClient against POST /v1/systemone.
func (s *llamaServerRunner) SystemOneDecisions(ctx context.Context, req DecisionsRequest) (DecisionsResponse, error) {
	if len(req.Questions) == 0 {
		return DecisionsResponse{
			Model:   req.Model,
			Answers: map[string]json.RawMessage{},
		}, nil
	}
	if err := s.sem.Acquire(ctx, 1); err != nil {
		return DecisionsResponse{}, err
	}
	defer s.sem.Release(1)

	status, err := s.getServerStatusRetry(ctx)
	if err != nil {
		return DecisionsResponse{}, err
	}
	if status != ServerStatusReady {
		return DecisionsResponse{}, fmt.Errorf("unexpected server status: %s", status)
	}

	body := map[string]any{
		"state":     req.State,
		"questions": req.Questions,
	}
	if len(req.Images) > 0 {
		body["images"] = req.Images
	}
	data, err := json.Marshal(body)
	if err != nil {
		return DecisionsResponse{}, err
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, fmt.Sprintf("http://127.0.0.1:%d/v1/systemone", s.port), bytes.NewReader(data))
	if err != nil {
		return DecisionsResponse{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")

	resp, err := s.httpClient().Do(httpReq)
	if err != nil {
		return DecisionsResponse{}, err
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return DecisionsResponse{}, err
	}
	if resp.StatusCode >= 400 {
		return DecisionsResponse{}, api.StatusError{StatusCode: resp.StatusCode, ErrorMessage: string(raw)}
	}

	return decodeDecisionsHTTP(raw, req)
}
