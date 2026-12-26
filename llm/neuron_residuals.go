package llm

import (
	"fmt"

	"github.com/ollama/ollama/api"
	ggmlbackend "github.com/ollama/ollama/ml/backend/ggml"
)

// attachNeuronResiduals fills NeuronResiduals / NeuronExpertResiduals / NeuronSteerHash
// from resolved pushes. Used on the legacy runner and llama-server paths only.
func attachNeuronResiduals(req *CompletionRequest, modelPath string) error {
	if req == nil || req.Options == nil {
		return nil
	}
	if req.Options.CalibrateResidual {
		return fmt.Errorf("calibrate_residual requires the Go engine; dose_unit residual is unavailable on this runner")
	}
	if len(req.Options.ResolvedNeurons) == 0 {
		return nil
	}
	pushes := make([]ggmlbackend.ResidualPush, 0, len(req.Options.ResolvedNeurons))
	for _, p := range req.Options.ResolvedNeurons {
		if p.IsMul() {
			return fmt.Errorf("mode mul is not forwarded by this runner; use the Go engine, or POST neuron_mul_dense to llama-server")
		}
		if p.Raw == 0 {
			continue
		}
		pushes = append(pushes, ggmlbackend.ResidualPush{Layer: p.Layer, Expert: p.Expert, N: p.N, Raw: p.Raw})
	}
	if len(pushes) == 0 {
		return nil
	}
	dense, err := ggmlbackend.SumResidualVectors(modelPath, pushes)
	if err != nil {
		return fmt.Errorf("neuron residuals: %w", err)
	}
	expert, err := ggmlbackend.SumExpertResidualVectors(modelPath, pushes)
	if err != nil {
		return fmt.Errorf("neuron expert residuals: %w", err)
	}
	if len(dense) > 0 {
		req.NeuronResiduals = dense
	}
	if len(expert) > 0 {
		req.NeuronExpertResiduals = expert
	}
	req.NeuronSteerHash = api.NeuronSteerHash(req.Options.ResolvedNeurons)
	return nil
}
