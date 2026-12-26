package neuronatlas

import (
	"fmt"
	"strings"
)

// RefuseIndex returns a user-facing error when the model cannot be indexed.
// Callers pass IsMLX, ModelPath, and WeightBlobDigest from the resolved Model.
func RefuseIndex(isMLX bool, modelPath, digest string) error {
	if isMLX {
		return fmt.Errorf("atlas index refuses safetensors/MLX models until a reader exists")
	}
	if strings.TrimSpace(modelPath) == "" {
		return fmt.Errorf("atlas index requires a local GGUF path (remote/speech models are refused)")
	}
	if strings.TrimSpace(digest) == "" {
		return fmt.Errorf("atlas index: empty weight blob digest")
	}
	return nil
}
