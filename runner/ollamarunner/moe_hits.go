package ollamarunner

import (
	"encoding/binary"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/ml"
)

// countMoESelectedHits counts how many TopK slots matched a pushed routed expert.
func countMoESelectedHits(selected ml.Tensor, pushed map[int]struct{}) int {
	if selected == nil || len(pushed) == 0 {
		return 0
	}
	raw := selected.Bytes()
	if len(raw) < 4 {
		return 0
	}
	n := 0
	for i := 0; i+4 <= len(raw); i += 4 {
		id := int(int32(binary.LittleEndian.Uint32(raw[i : i+4])))
		if _, ok := pushed[id]; ok {
			n++
		}
	}
	// Shared expert is not in TopK; ignore ExpertShared here.
	if _, ok := pushed[api.ExpertShared]; ok && n == 0 && len(pushed) == 1 {
		return 0
	}
	return n
}
