package server

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
	"github.com/ollama/ollama/manifest"
	ggmlbackend "github.com/ollama/ollama/ml/backend/ggml"
	"github.com/ollama/ollama/server/neuroncatalog"
	"github.com/ollama/ollama/server/neuronmap"
	modeltype "github.com/ollama/ollama/types/model"
)

// columnNormMissingAddress reports a tensor the graph does not add on this layer.
// Kokoro stores one down and reuses it. HRM stores the low and high stacks and
// reuses them on later cycles. Kimi-K3 and Kimi-K3.1 store a dense down only on
// the lead layers. Zonos3 stores a dense down only on the lead layers.
// Clover-MoE omits the shared expert when the shared count is
// 0. Granite-MoE omits it when the shared feed-forward length is 0. A missing
// routed down on those two files stays a server error. An unreadable tensor
// that is present stays a server error.
func columnNormMissingAddress(arch string, mixed bool, expert *int, err error) (string, bool) {
	if err == nil || !strings.Contains(err.Error(), "not found") {
		return "", false
	}
	if expert != nil && *expert == api.ExpertShared && (arch == "clover_moe" || arch == "granitemoe") {
		return "ffn_down_shexp", true
	}
	switch arch {
	case "nemotron_h", "nemotron_h_moe", "deci", "maion-coder", "kokoro", "hrm_text", "kimi-k3", "kimi-k31", "zonos3":
	default:
		if !mixed {
			return "", false
		}
	}
	kind := "dense ffn_down"
	if expert != nil {
		if *expert == api.ExpertShared {
			kind = "ffn_down_shexp"
		} else {
			kind = "ffn_down_exps"
		}
	}
	return kind, true
}

func refuseNeuronMap(c *gin.Context, model string) bool {
	if err := neuronmap.ParsePolicy(envconfig.NeuronMap()).Check(model); err != nil {
		c.JSON(http.StatusForbidden, gin.H{"error": err.Error()})
		return true
	}
	return false
}

// NeuronColumnNormsRequest is POST /api/neurons/column-norms.
type NeuronColumnNormsRequest struct {
	Model  string `json:"model"`
	Layer  int    `json:"layer"`
	Expert *int   `json:"expert,omitempty"`
}

// NeuronColumnNormsHandler returns per-channel L2 norms of blk.{layer}.ffn_down.weight
// or, with expert, ffn_down_exps / ffn_down_shexp.
func (s *Server) NeuronColumnNormsHandler(c *gin.Context) {
	var req NeuronColumnNormsRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}
	if refuseNeuronMap(c, req.Model) {
		return
	}
	m, err := GetModel(req.Model)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}
	fp, err := neuronFingerprint(m)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	moe := false
	mixed := false
	switch fp.Architecture {
	case "qwen", "qwen2", "qwen2vl", "qwen25vl", "qwen3", "qwen3vl", "qwen3tts", "qwen35", "gemma", "gemma2", "gemma3", "gemma3n", "gemma4-assistant", "glm4", "glmocr", "command-r", "cohere2", "falcon", "falcon-h1", "baichuan", "starcoder2", "xverse", "orion", "chatglm", "bloom", "codeshell", "jais", "jais2", "starcoder", "mpt", "refact", "openelm", "arcee", "gptneox", "gpt2", "plamo", "seed_oss", "maincoder", "maion-coder", "spark2_5", "plm", "ernie4_5", "sensenova_u1", "rwkv6", "rwkv6qwen2", "rwkv7", "arwkv7", "minicpm3", "graniteswitch", "muse-glimmer", "limite", "talkie", "bitnet", "plamo2", "plamo3", "deci", "apertus", "exaone", "exaone4", "internlm2", "olmo", "olmo2", "olmo3", "phi2", "phi3", "smollm3", "stablelm", "mllama", "lfm2", "lfm3", "ricursive", "nanbeige", "hunyuan-dense", "hunyuan_vl", "hrm_text", "nemotron", "nemotron_h", "mamba", "mamba2", "dream", "llada", "chameleon", "cogvlm", "paddleocr", "t5", "t5encoder", "bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3", "modern-bert", "neo-bert", "eurobert", "gemma-embedding", "gemma-embedding2", "pangu-embedded", "kokoro", "pockettts", "tiny-voca", "zonos3", "eagle3", "dflash-draft", "clef", "vllm-decision2", "laya":
	case "dflash":
		mixed = true
		if req.Expert != nil {
			moe = true
		}
	case "gemma4", "lfm2moe", "jamba", "arctic", "beam", "mimo2", "grok", "nomic-bert-moe", "mistral3", "minicpm", "granite":
		mixed = true
		if req.Expert != nil {
			moe = true
		}
	case "deepseek", "dots1", "flint", "ernie4_5-moe", "afmoe", "granite_swa", "granitehybrid", "bailingmoe2", "bailingmoe3", "cohere2moe", "glm5-next", "glm-dsa", "xing4_0", "laguna", "k2-horizon", "kimi-linear", "dots3note", "minimax-m3", "mistral-large4", "mistral4", "step35", "hy_v3", "hy_v4", "deepseek32", "deepseek2", "glm4moelite", "glm4moe", "exaone-moe", "deepseekocr", "deepseek2-ocr":
		mixed = true
		if req.Expert != nil {
			moe = true
		}
	case "llama4":
		mixed = true
		if req.Expert != nil {
			moe = true
		}
	case "llama", "llama-embed":
		ok, err := modelDenseLlamaSteerable(m)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if ok {
			break
		}
		moeOK, err := modelExpertLlamaSteerable(m)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if !moeOK {
			c.JSON(http.StatusBadRequest, gin.H{"error": "column norms require dense or expert-down llama"})
			return
		}
		moe = true
	case "kimi-k3", "kimi-k31":
		// Dense lead is SITU then ffn_down. The shared expert is a full-width SITU down.
		// Routed experts are latent and are not addresses. The kimi-k31 DSA indexer is not an address.
	case "granitemoe":
		denseGranite, err := graniteMoeDenseFile(m)
		if err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
			return
		}
		if !denseGranite {
			moe = true
		}
	case "qwen2moe", "qwen3moe", "qwen3vlmoe", "qwen35moe", "qwen3next", "gptoss", "gpt-oss", "nemotron_h_moe", "olmoe", "phimoe", "dbrx", "maple", "smallthinker", "minimax-m2", "minimax-01", "mellum", "grovemoe", "inkling2", "zaya1", "llada-moe", "rnd1", "hunyuan-moe", "clover_moe", "bailingmoe", "deepseek4", "deepseek41", "qwen4exp", "kolibri1":
		moe = true
	default:
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("column norms unsupported for architecture %s", fp.Architecture)})
		return
	}
	if moe && !mixed && req.Expert == nil && fp.Architecture != "nemotron_h_moe" {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("architecture %s requires expert on column-norms", fp.Architecture)})
		return
	}
	if !moe && !mixed && req.Expert != nil && !kimiSharedExpert(fp.Architecture, req.Expert) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("architecture %s does not accept expert on column-norms", fp.Architecture)})
		return
	}
	if (fp.Architecture == "gptoss" || fp.Architecture == "gpt-oss" || fp.Architecture == "gemma4" || fp.Architecture == "lfm2moe" || fp.Architecture == "jamba" || fp.Architecture == "arctic" || fp.Architecture == "beam" || fp.Architecture == "mimo2" || fp.Architecture == "grok" || fp.Architecture == "olmoe" || fp.Architecture == "phimoe" || fp.Architecture == "dbrx" || fp.Architecture == "maple" || fp.Architecture == "smallthinker" || fp.Architecture == "minimax-m2" || fp.Architecture == "minimax-01" || fp.Architecture == "mellum" || fp.Architecture == "grovemoe" || fp.Architecture == "inkling2" || fp.Architecture == "zaya1" || fp.Architecture == "llada-moe" || fp.Architecture == "rnd1" || fp.Architecture == "nomic-bert-moe" || fp.Architecture == "qwen3moe" || fp.Architecture == "qwen3vlmoe" || fp.Architecture == "mistral3" || fp.Architecture == "llama" || fp.Architecture == "llama-embed") &&
		req.Expert != nil && *req.Expert == api.ExpertShared {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("architecture %s has no shared expert", fp.Architecture)})
		return
	}
	if req.Layer < 0 || req.Layer >= fp.BlockCount {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d out of range [0,%d)", req.Layer, fp.BlockCount)})
		return
	}
	meta, err := llm.LoadModelMetadata(m.ModelPath)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if mtpSteerLayer(meta.KV(), meta.Tensors().Items(), req.Layer) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d is an MTP block and is not an address", req.Layer)})
		return
	}
	if ernieInterleaveSkips(meta.KV(), req.Layer) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d is between MoE steps and is not an address", req.Layer)})
		return
	}
	names := make([]string, 0, len(meta.Tensors().Items()))
	for _, t := range meta.Tensors().Items() {
		if t != nil {
			names = append(names, t.Name)
		}
	}
	if req.Expert == nil && neuronmap.SplitFileRoutedOnly(fp.Architecture, names) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("architecture %s requires expert on column-norms", fp.Architecture)})
		return
	}
	if req.Expert != nil && neuronmap.SplitFileDenseOnly(fp.Architecture, names) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("architecture %s does not accept expert on column-norms", fp.Architecture)})
		return
	}
	if latentRoutedExpert(fp.Architecture, meta.Tensors().Items(), req.Layer, req.Expert) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d routed expert is latent and is not an address", req.Layer)})
		return
	}
	var norms []float32
	if moe && req.Expert != nil {
		norms, err = ggmlbackend.ExpertColumnNormsFromGGUF(m.ModelPath, req.Layer, *req.Expert)
	} else if fp.Architecture == "nemotron_h" || fp.Architecture == "nemotron_h_moe" {
		norms, err = nemotronDenseOrSSMNorms(m.ModelPath, req.Layer)
	} else if kimiSharedExpert(fp.Architecture, req.Expert) {
		norms, err = ggmlbackend.ExpertColumnNormsFromGGUF(m.ModelPath, req.Layer, *req.Expert)
	} else if fp.Architecture == "rwkv7" || fp.Architecture == "rwkv6" {
		norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(m.ModelPath, fmt.Sprintf("blk.%d.channel_mix_value.weight", req.Layer))
	} else if fp.Architecture == "mamba" || fp.Architecture == "mamba2" {
		norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(m.ModelPath, fmt.Sprintf("blk.%d.ssm_out.weight", req.Layer))
	} else if fp.Architecture == "t5encoder" {
		norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(m.ModelPath, fmt.Sprintf("enc.blk.%d.ffn_down.weight", req.Layer))
	} else if fp.Architecture == "t5" {
		norms, err = ggmlbackend.ColumnNormsFromNamedGGUF(m.ModelPath, fmt.Sprintf("dec.blk.%d.ffn_down.weight", req.Layer))
	} else {
		norms, err = ggmlbackend.ColumnNormsFromGGUF(m.ModelPath, req.Layer)
	}
	if err == nil && fp.Architecture == "grok" && req.Expert == nil && !tensorNamed(meta.Tensors().Items(), fmt.Sprintf("blk.%d.ffn_up.weight", req.Layer)) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d has no ffn_up", req.Layer)})
		return
	}
	if err == nil && kimiSharedExpert(fp.Architecture, req.Expert) && !tensorNamed(meta.Tensors().Items(), fmt.Sprintf("blk.%d.ffn_gate_shexp.weight", req.Layer)) {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d has no ffn_gate_shexp", req.Layer)})
		return
	}
	if err == nil && routerSplitsLayer(fp.Architecture) {
		routed := tensorNamed(meta.Tensors().Items(), fmt.Sprintf("blk.%d.ffn_gate_inp.weight", req.Layer))
		if req.Expert == nil && routed {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d has ffn_gate_inp", req.Layer)})
			return
		}
		if req.Expert != nil && !routed {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d has no ffn_gate_inp", req.Layer)})
			return
		}
	}
	if err != nil {
		// A missing address tensor is the caller's layer, not a failed read.
		// Mixed files name the address class. Nemotron-H attention, Deci with
		// no feed-forward, Maion-Coder latent layers, Kokoro passes after the
		// stored layer, HRM cycles after the stored blocks, and Kimi-K3 layers
		// after the dense lead are inside block_count and have no dense down.
		// Clover-MoE and Granite-MoE can omit the shared expert on a valid file.
		if kind, ok := columnNormMissingAddress(fp.Architecture, mixed, req.Expert, err); ok {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("layer %d has no %s", req.Layer, kind)})
			return
		}
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	hasMTP := false
	if meta, err := llm.LoadModelMetadata(m.ModelPath); err == nil {
		for _, t := range meta.Tensors().Items() {
			if t != nil && strings.HasPrefix(t.Name, "mtp.") {
				hasMTP = true
				break
			}
		}
	}
	out := gin.H{
		"model":               req.Model,
		"layer":               req.Layer,
		"architecture":        fp.Architecture,
		"block_count":         fp.BlockCount,
		"embedding_length":    fp.EmbeddingLen,
		"feed_forward_length": fp.FeedForward,
		"blob_digest":         strings.TrimSpace(m.WeightBlobDigest),
		"norms":               norms,
		"has_mtp":             hasMTP,
	}
	if req.Expert != nil {
		out["expert"] = *req.Expert
	}
	c.JSON(http.StatusOK, out)
}

// NeuronAttachRequest is POST /api/neurons/attach.
type NeuronAttachRequest struct {
	Model   string          `json:"model"`
	Path    string          `json:"path,omitempty"`
	Catalog json.RawMessage `json:"catalog,omitempty"`
}

// NeuronAttachHandler records backend_paths.neuron_catalog for the model.
func (s *Server) NeuronAttachHandler(c *gin.Context) {
	var req NeuronAttachRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	req.Model = strings.TrimSpace(req.Model)
	if req.Model == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}
	if refuseNeuronMap(c, req.Model) {
		return
	}
	ref, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	name, err := getExistingName(ref.Name)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("model '%s' not found", req.Model)})
		return
	}

	path := strings.TrimSpace(req.Path)
	if path == "" {
		if len(req.Catalog) == 0 {
			c.JSON(http.StatusBadRequest, gin.H{"error": "path or catalog is required"})
			return
		}
		if _, err := neuroncatalog.ParseFile(req.Catalog); err != nil {
			c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("catalog: %v", err)})
			return
		}
		path = neuronCatalogFilePath(req.Model)
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
		if err := os.WriteFile(path, append(append([]byte(nil), req.Catalog...), '\n'), 0o644); err != nil {
			c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
			return
		}
	} else if _, err := os.Stat(path); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": fmt.Sprintf("catalog path: %v", err)})
		return
	}

	if err := setNeuronCatalogPath(name, path); err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	neuroncatalog.InvalidateOverlays()

	c.JSON(http.StatusOK, gin.H{
		"model": req.Model,
		"path":  path,
	})
}

func neuronCatalogFilePath(modelName string) string {
	safe := strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			return r
		case r == '/' || r == ':':
			return '-'
		default:
			return '_'
		}
	}, modelName)
	dir := filepath.Join(envconfig.Models(), "neuron-catalogs")
	return filepath.Join(dir, safe+".json")
}

func setNeuronCatalogPath(name modeltype.Name, catalogPath string) error {
	mf, err := manifest.ParseNamedManifest(name)
	if err != nil {
		return err
	}
	cfg, err := readManifestConfig(mf)
	if err != nil {
		return err
	}
	if cfg.BackendPaths == nil {
		cfg.BackendPaths = map[string]string{}
	}
	if cfg.BackendPaths[modeltype.BackendPathNeuronCatalog] == catalogPath {
		return nil
	}
	cfg.BackendPaths[modeltype.BackendPathNeuronCatalog] = catalogPath
	layers := append([]manifest.Layer(nil), mf.Layers...)
	configLayer, err := createConfigLayer(cfg)
	if err != nil {
		return err
	}
	return manifest.WriteManifest(name, *configLayer, layers)
}
