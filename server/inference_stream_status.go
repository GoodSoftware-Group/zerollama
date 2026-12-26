package server

import (
	"context"
	"time"

	"github.com/ollama/ollama/api"
)

func generateStatusChunk(model, status, detail string, position, queueDepth int) api.GenerateResponse {
	return api.GenerateResponse{
		Model:      model,
		CreatedAt:  time.Now().UTC(),
		Done:       false,
		Status:     status,
		Position:   position,
		QueueDepth: queueDepth,
		Detail:     detail,
	}
}

func chatStatusChunk(model, status, detail string, position, queueDepth int) api.ChatResponse {
	return api.ChatResponse{
		Model:      model,
		CreatedAt:  time.Now().UTC(),
		Done:       false,
		Message:    api.Message{Role: "assistant"},
		Status:     status,
		Position:   position,
		QueueDepth: queueDepth,
		Detail:     detail,
	}
}

func writeGenerateStatus(ctx context.Context, ch chan<- any, model, status, detail string, position, queueDepth int) {
	if ch == nil {
		return
	}
	// A full channel whose reader has exited must not pin this goroutine.
	// The runner is already reserved, and the retry dies before it can
	// resume the prefix.
	deliverStreamChunk(ctx, ch, generateStatusChunk(model, status, detail, position, queueDepth))
}

func writeChatStatus(ctx context.Context, ch chan<- any, model, status, detail string, position, queueDepth int) {
	if ch == nil {
		return
	}
	deliverStreamChunk(ctx, ch, chatStatusChunk(model, status, detail, position, queueDepth))
}

func (s *Server) waitRunnerWithStatus(
	ctx context.Context,
	modelName string,
	ticket uint64,
	runnerCh <-chan *runnerRef,
	errCh <-chan error,
	statusCh chan<- any,
	writeStatus func(ctx context.Context, ch chan<- any, model, status, detail string, position, queueDepth int),
) (*runnerRef, error) {
	writeStatus(ctx, statusCh, modelName, "accepted", "request accepted", 0, 0)

	if ticket == 0 {
		select {
		case runner := <-runnerCh:
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if runner != nil && runner.loading {
				writeStatus(ctx, statusCh, modelName, "loading", "loading model into memory", 0, 0)
			}
			writeStatus(ctx, statusCh, modelName, "generating", "generating response", 0, 0)
			return runner, nil
		case err := <-errCh:
			return nil, err
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	ticker := time.NewTicker(400 * time.Millisecond)
	defer ticker.Stop()

	lastDetail := ""
	for {
		select {
		case runner := <-runnerCh:
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			if runner != nil && runner.loading {
				writeStatus(ctx, statusCh, modelName, "loading", "loading model into memory", 0, 0)
			}
			writeStatus(ctx, statusCh, modelName, "generating", "generating response", 0, 0)
			return runner, nil
		case err := <-errCh:
			return nil, err
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-ticker.C:
			if s == nil || s.sched == nil {
				continue
			}
			status, detail, position, depth := s.sched.WaitStatus(ticket)
			if status == "" || detail == lastDetail {
				continue
			}
			lastDetail = detail
			writeStatus(ctx, statusCh, modelName, status, detail, position, depth)
		}
	}
}
