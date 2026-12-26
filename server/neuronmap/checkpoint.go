package neuronmap

import (
	"encoding/json"
	"fmt"
	"os"
	"sync"
)

// CheckpointKey identifies one completed rollout.
type CheckpointKey struct {
	Layer  int     `json:"layer"`
	Expert *int    `json:"expert,omitempty"`
	N      int     `json:"n"`
	Sign   int     `json:"sign"`
	Length float32 `json:"length"`
	Prompt string  `json:"prompt"`
	Kind   string  `json:"kind"` // baseline|candidate|control|collapse
}

// CheckpointStore is a JSONL resume log of completed rollouts.
type CheckpointStore struct {
	mu   sync.Mutex
	path string
	done map[string]string // key -> reply text
}

func checkpointID(k CheckpointKey) string {
	b, _ := json.Marshal(k)
	return string(b)
}

// OpenCheckpoint loads an existing JSONL checkpoint file (or starts empty).
func OpenCheckpoint(path string) (*CheckpointStore, error) {
	s := &CheckpointStore{path: path, done: map[string]string{}}
	if path == "" {
		return s, nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return s, nil
		}
		return nil, err
	}
	lines := splitLines(string(b))
	for _, line := range lines {
		if line == "" {
			continue
		}
		var row struct {
			Key   CheckpointKey `json:"key"`
			Reply string        `json:"reply"`
		}
		if err := json.Unmarshal([]byte(line), &row); err != nil {
			return nil, fmt.Errorf("checkpoint: %w", err)
		}
		s.done[checkpointID(row.Key)] = row.Reply
	}
	return s, nil
}

func splitLines(s string) []string {
	var out []string
	start := 0
	for i := 0; i < len(s); i++ {
		if s[i] == '\n' {
			out = append(out, s[start:i])
			start = i + 1
		}
	}
	if start < len(s) {
		out = append(out, s[start:])
	}
	return out
}

// Get returns a cached reply when present.
func (s *CheckpointStore) Get(k CheckpointKey) (string, bool) {
	if s == nil {
		return "", false
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	v, ok := s.done[checkpointID(k)]
	return v, ok
}

// Put records a completed rollout.
func (s *CheckpointStore) Put(k CheckpointKey, reply string) error {
	if s == nil || s.path == "" {
		if s != nil {
			s.mu.Lock()
			s.done[checkpointID(k)] = reply
			s.mu.Unlock()
		}
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.done[checkpointID(k)] = reply
	f, err := os.OpenFile(s.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	row := struct {
		Key   CheckpointKey `json:"key"`
		Reply string        `json:"reply"`
	}{Key: k, Reply: reply}
	b, err := json.Marshal(row)
	if err != nil {
		return err
	}
	if _, err := f.Write(append(b, '\n')); err != nil {
		return err
	}
	return nil
}
