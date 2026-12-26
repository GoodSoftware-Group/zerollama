package server

import (
	"fmt"
	"math"
	"strings"
	"sync"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	ggmlbackend "github.com/ollama/ollama/ml/backend/ggml"
	"github.com/ollama/ollama/server/neuronresidual"
)

type columnNormKey struct {
	path   string
	layer  int
	expert int // math.MinInt32 when dense
}

const denseNormExpert = int(^uint(0) >> 1)

var columnNormCache sync.Map // columnNormKey -> []float32

func columnNormForPush(modelPath, arch string, layer int, expert *int, n int) (float32, error) {
	ek := denseNormExpert
	if expert != nil {
		ek = *expert
	}
	key := columnNormKey{path: modelPath, layer: layer, expert: ek}
	var norms []float32
	if v, ok := columnNormCache.Load(key); ok {
		norms = v.([]float32)
	} else {
		var err error
		if expert == nil {
			switch arch {
			case "mamba", "mamba2":
				norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(modelPath, fmt.Sprintf("blk.%d.ssm_out.weight", layer))
			case "rwkv6", "rwkv7":
				norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(modelPath, fmt.Sprintf("blk.%d.channel_mix_value.weight", layer))
			case "t5":
				norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(modelPath, fmt.Sprintf("dec.blk.%d.ffn_down.weight", layer))
			case "t5encoder":
				norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(modelPath, fmt.Sprintf("enc.blk.%d.ffn_down.weight", layer))
			default:
				if arch == "nemotron_h" || arch == "nemotron_h_moe" {
					norms, err = nemotronDenseOrSSMNorms(modelPath, layer)
				} else {
					norms, err = ggmlbackend.ColumnNormsFromGGUF(modelPath, layer)
				}
			}
		} else {
			norms, err = ggmlbackend.ExpertColumnNormsFromGGUF(modelPath, layer, *expert)
		}
		if err != nil {
			return 0, err
		}
		columnNormCache.Store(key, norms)
	}
	if n < 0 || n >= len(norms) {
		return 0, fmt.Errorf("n %d out of range for column norms [0,%d)", n, len(norms))
	}
	norm := norms[n]
	if norm <= 0 || math.IsNaN(float64(norm)) || math.IsInf(float64(norm), 0) {
		return 0, fmt.Errorf("column norm %v is not usable for layer %d n %d", norm, layer, n)
	}
	return norm, nil
}

// nemotronDenseOrSSMNorms reads ffn_down. A recurrent layer has no such tensor
// and the graph adds ssm_out. A down that is present but unreadable stays an error.
func nemotronDenseOrSSMNorms(path string, layer int) ([]float32, error) {
	norms, err := ggmlbackend.ColumnNormsFromGGUF(path, layer)
	if err != nil && strings.Contains(err.Error(), "not found") {
		return ggmlbackend.ColumnNormsFromNamedGGUF(path, fmt.Sprintf("blk.%d.ssm_out.weight", layer))
	}
	return norms, err
}

func residualMedianPath(digest string) string {
	return neuronresidual.PathForDigest(envconfig.Models(), digest)
}

// convertNeuronDoses turns add-mode dose into raw. Mul entries keep Raw as the factor.
// Residual unit needs a calibrated median file for this weight digest.
func convertNeuronDoses(model *Model, pushes []api.NeuronPush) ([]api.NeuronPush, error) {
	if len(pushes) == 0 {
		return pushes, nil
	}
	out := make([]api.NeuronPush, len(pushes))
	copy(out, pushes)
	var medians map[int]float32
	mediansLoaded := false
	arch := neuronArch(model)
	for i := range out {
		p := &out[i]
		if p.IsMul() {
			continue
		}
		if p.Dose == nil {
			continue
		}
		unit := strings.TrimSpace(strings.ToLower(p.DoseUnit))
		if unit == "" {
			unit = api.DoseUnitLength
		}
		norm, err := columnNormForPush(model.ModelPath, arch, p.Layer, p.Expert, p.N)
		if err != nil {
			return nil, err
		}
		switch unit {
		case api.DoseUnitLength:
			raw, err := ggmlbackend.RawForWrittenLength(*p.Dose, norm)
			if err != nil {
				return nil, err
			}
			p.Raw = raw
			p.DoseUnit = api.DoseUnitLength
		case api.DoseUnitResidual:
			if !supportsResidualDose(model) {
				return nil, fmt.Errorf("dose_unit residual is not supported on architecture %s; use length", neuronArch(model))
			}
			if !mediansLoaded {
				path := residualMedianPath(model.WeightBlobDigest)
				if path == "" {
					return nil, fmt.Errorf("dose_unit residual requires a weight blob digest")
				}
				doc, err := neuronresidual.LoadForDigest(path, model.WeightBlobDigest)
				if err != nil {
					return nil, fmt.Errorf("dose_unit residual: %w; run `zerollama neurons calibrate-residual %s`", err, model.ShortName)
				}
				medians = doc.Medians
				mediansLoaded = true
			}
			med, ok := medians[p.Layer]
			if !ok || med <= 0 || math.IsNaN(float64(med)) {
				return nil, fmt.Errorf("dose_unit residual: no median for layer %d; run `zerollama neurons calibrate-residual %s`", p.Layer, model.ShortName)
			}
			raw, err := ggmlbackend.RawForWrittenLength(*p.Dose*med, norm)
			if err != nil {
				return nil, err
			}
			p.Raw = raw
			p.DoseUnit = api.DoseUnitResidual
		default:
			return nil, fmt.Errorf("dose_unit %q is not supported", p.DoseUnit)
		}
	}
	return coalesceNeuronPushes(out), nil
}

func neuronArch(model *Model) string {
	if model == nil {
		return ""
	}
	fp, err := neuronFingerprint(model)
	if err != nil {
		return ""
	}
	return fp.Architecture
}

func supportsResidualDose(model *Model) bool {
	arch := neuronArch(model)
	switch arch {
	case "qwen3", "qwen3vl", "qwen3vlmoe", "qwen25vl", "qwen35", "qwen3moe", "qwen35moe", "qwen3next",
		"gemma3", "gemma3n", "gemma4", "gptoss", "gpt-oss", "deepseek2", "llama4", "glm4moelite", "deepseekocr", "glmocr", "olmo3", "mistral3", "mllama", "lfm2", "lfm2moe", "nemotron_h", "nemotron_h_moe", "bert", "nomic-bert":
		return true
	default:
		// llama, qwen2, gemma, and gemma2 run on in-process llama.cpp. jina-bert and nomic-bert-moe do too.
		return false
	}
}

type coalesceKey struct {
	mode   string
	layer  int
	expert int
	n      int
}

func coalesceNeuronPushes(pushes []api.NeuronPush) []api.NeuronPush {
	if len(pushes) <= 1 {
		return pushes
	}
	type acc struct {
		p      api.NeuronPush
		add    float32
		mul    float32
		hasMul bool
	}
	order := make([]coalesceKey, 0, len(pushes))
	m := map[coalesceKey]*acc{}
	for _, p := range pushes {
		ek := denseNormExpert
		if p.Expert != nil {
			ek = *p.Expert
		}
		mode := api.NeuronModeAdd
		if p.IsMul() {
			mode = api.NeuronModeMul
		}
		k := coalesceKey{mode: mode, layer: p.Layer, expert: ek, n: p.N}
		a, ok := m[k]
		if !ok {
			cp := p
			a = &acc{p: cp, mul: 1}
			m[k] = a
			order = append(order, k)
		}
		if mode == api.NeuronModeMul {
			a.mul *= p.Raw
			a.hasMul = true
			a.p.Dose = p.Dose
			a.p.Mode = api.NeuronModeMul
		} else {
			a.add += p.Raw
			if p.Dose != nil {
				a.p.Dose = p.Dose
				a.p.DoseUnit = p.DoseUnit
			}
			if a.p.Label == "" {
				a.p.Label = p.Label
			}
			if a.p.ID == "" {
				a.p.ID = p.ID
			}
		}
	}
	out := make([]api.NeuronPush, 0, len(order))
	for _, k := range order {
		a := m[k]
		if a.hasMul {
			a.p.Raw = a.mul
			a.p.Mode = api.NeuronModeMul
		} else {
			a.p.Raw = a.add
			if a.p.Mode == "" {
				a.p.Mode = api.NeuronModeAdd
			}
		}
		if a.p.Raw == 0 && !a.p.IsMul() {
			continue
		}
		out = append(out, a.p)
	}
	return out
}
