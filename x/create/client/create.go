// Package client provides client-side model creation for safetensors-based models.
//
// This package is in x/ because the safetensors model storage format is under development.
// It also exists to break an import cycle: server imports x/create, so x/create
// cannot import server. This sub-package can import server because server doesn't
// import it.
package client

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/convert"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/parser"
	"github.com/ollama/ollama/progress"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/create"
	imagemanifest "github.com/ollama/ollama/x/imagegen/manifest"
	"github.com/ollama/ollama/x/safetensors"
)

// MinOllamaVersion is the minimum Ollama version required for safetensors models.
const MinOllamaVersion = "0.30.11"

// ModelfileConfig holds configuration extracted from a Modelfile.
type ModelfileConfig struct {
	Template   string
	System     string
	License    string
	Draft      string
	Parser     string
	Renderer   string
	Parameters map[string]any
}

var ignoredModelfileParameters = []string{
	"penalize_newline",
	"low_vram",
	"f16_kv",
	"logits_all",
	"vocab_only",
	"use_mlock",
	"mirostat",
	"mirostat_tau",
	"mirostat_eta",
}

// ConfigFromModelfile extracts the model directory and x/create-specific
// Modelfile configuration from a parsed Modelfile.
func ConfigFromModelfile(modelfile *parser.Modelfile) (string, *ModelfileConfig, error) {
	var modelDir string
	mfConfig := &ModelfileConfig{}

	for _, cmd := range modelfile.Commands {
		switch cmd.Name {
		case "model":
			modelDir = cmd.Args
		case "template":
			mfConfig.Template = cmd.Args
		case "system":
			mfConfig.System = cmd.Args
		case "license":
			mfConfig.License = cmd.Args
		case "draft":
			mfConfig.Draft = cmd.Args
		case "parser":
			mfConfig.Parser = cmd.Args
		case "renderer":
			mfConfig.Renderer = cmd.Args
		case "adapter", "message", "requires":
			continue
		default:
			if slices.Contains(ignoredModelfileParameters, cmd.Name) {
				continue
			}

			ps, err := api.FormatParams(map[string][]string{cmd.Name: {cmd.Args}})
			if err != nil {
				return "", nil, err
			}

			if mfConfig.Parameters == nil {
				mfConfig.Parameters = make(map[string]any)
			}

			for k, v := range ps {
				if ks, ok := mfConfig.Parameters[k].([]string); ok {
					mfConfig.Parameters[k] = append(ks, v.([]string)...)
				} else if vs, ok := v.([]string); ok {
					mfConfig.Parameters[k] = vs
				} else {
					mfConfig.Parameters[k] = v
				}
			}
		}
	}

	if modelDir == "" {
		modelDir = "."
	}

	mergeGenerationConfigParams(modelDir, mfConfig)

	return modelDir, mfConfig, nil
}

func mergeGenerationConfigParams(modelDir string, mf *ModelfileConfig) {
	if mf == nil {
		return
	}
	data, err := os.ReadFile(filepath.Join(modelDir, "generation_config.json"))
	if err != nil {
		return
	}
	gen := api.SamplingMapFromGenerationConfig(data)
	if len(gen) == 0 {
		return
	}
	if mf.Parameters == nil {
		mf.Parameters = make(map[string]any)
	}
	for k, v := range gen {
		if _, ok := mf.Parameters[k]; !ok {
			mf.Parameters[k] = v
		}
	}
}

// CreateOptions holds all options for model creation.
type CreateOptions struct {
	ModelName     string
	ModelDir      string
	Quantize      string // "int4", "int8", "nvfp4", "mxfp4", or "mxfp8" for quantization
	DraftQuantize string // optional quantization level for draft model tensors
	LinkDir       bool   // register *.safetensors in place (source_dir); no tensor blob copy
	Modelfile     *ModelfileConfig
	BaseConfig    *model.ConfigV2
}

// CreateModel imports a model from a local directory.
// This creates blobs and manifest directly on disk, bypassing the HTTP API.
// Automatically detects model type (safetensors LLM vs image gen) and routes accordingly.
func CreateModel(opts CreateOptions, p *progress.Progress) error {
	// Detect model type
	isSafetensors := create.IsSafetensorsModelDir(opts.ModelDir)
	isImageGen := create.IsTensorModelDir(opts.ModelDir)
	hasDraft := opts.Modelfile != nil && opts.Modelfile.Draft != ""
	isBaseModelWithDraft := hasDraft && !isSafetensors && create.IsSafetensorsLLMModel(opts.ModelDir)
	if opts.DraftQuantize != "" && !hasDraft {
		return fmt.Errorf("--draft-quantize requires a DRAFT model")
	}
	if opts.LinkDir {
		if !isSafetensors {
			return fmt.Errorf("--link requires a HuggingFace/mlx-lm directory (config.json + *.safetensors); got %s (pass --dir /path/to/pack)", opts.ModelDir)
		}
		if opts.Quantize != "" {
			return fmt.Errorf("--link cannot be combined with --quantize (in-place load uses the directory as-is)")
		}
		if hasDraft {
			return fmt.Errorf("--link cannot be combined with a DRAFT model")
		}
	}

	if !isSafetensors && !isImageGen && !isBaseModelWithDraft {
		return fmt.Errorf("%s is not a supported model directory (needs config.json + *.safetensors or model_index.json)", opts.ModelDir)
	}

	if hasDraft && !create.IsSafetensorsModelDir(opts.Modelfile.Draft) {
		return fmt.Errorf("draft %s is not a supported safetensors model directory", opts.Modelfile.Draft)
	}
	if hasDraft && isImageGen {
		return fmt.Errorf("draft models are only supported for safetensors LLM models")
	}

	// Determine model type settings
	var modelType, spinnerKey string
	var capabilities []string
	var parserName, rendererName string
	if isSafetensors {
		modelType = "safetensors model"
		spinnerKey = "create"
		capabilities = inferSafetensorsCapabilities(opts.ModelDir)

		// Set parser and renderer name based on architecture
		parserName = getParserName(opts.ModelDir)
		rendererName = getRendererName(opts.ModelDir)
	} else if isBaseModelWithDraft {
		modelType = "safetensors model"
		spinnerKey = "create"
	} else {
		modelType = "image generation model"
		spinnerKey = "imagegen"
		capabilities = []string{"image"}
	}

	// Set up progress spinner
	statusMsg := "importing " + modelType
	spinner := progress.NewSpinner(statusMsg)
	p.Add(spinnerKey, spinner)

	progressFn := func(msg string) {
		spinner.Stop()
		statusMsg = msg
		spinner = progress.NewSpinner(statusMsg)
		p.Add(spinnerKey, spinner)
	}

	var draftLayers []create.LayerInfo
	var err error
	if hasDraft {
		draftLayers, err = create.CreateDraftSafetensorsLayers(
			opts.Modelfile.Draft,
			"draft.",
			"draft",
			opts.DraftQuantize,
			newLayerCreator(),
			newTensorLayerCreator(),
			progressFn,
		)
		if err != nil {
			spinner.Stop()
			return err
		}
	}

	if isBaseModelWithDraft {
		err = createModelFromBaseWithDraft(opts, draftLayers, progressFn)
		spinner.Stop()
		if err != nil {
			return err
		}
		fmt.Printf("Created safetensors model '%s'\n", opts.ModelName)
		return nil
	}

	// Create the model using shared callbacks
	if isSafetensors {
		writer := newManifestWriter(opts, capabilities, parserName, rendererName)
		if len(draftLayers) > 0 {
			writer = appendLayersManifestWriter(writer, draftLayers)
		}
		if opts.LinkDir {
			err = create.LinkSafetensorsModel(
				opts.ModelName, opts.ModelDir,
				newLayerCreator(), writer, progressFn,
			)
		} else {
			err = create.CreateSafetensorsModel(
				opts.ModelName, opts.ModelDir, opts.Quantize,
				newLayerCreator(), newTensorLayerCreator(),
				writer,
				progressFn,
				newPackedTensorLayerCreator(),
			)
		}
	} else {
		err = create.CreateImageGenModel(
			opts.ModelName, opts.ModelDir, opts.Quantize,
			newLayerCreator(), newTensorLayerCreator(),
			newManifestWriter(opts, capabilities, "", ""),
			progressFn,
		)
	}

	spinner.Stop()
	if err != nil {
		return err
	}

	fmt.Printf("Created %s '%s'\n", modelType, opts.ModelName)
	return nil
}

func appendLayersManifestWriter(next create.ManifestWriter, extra []create.LayerInfo) create.ManifestWriter {
	return func(modelName string, config create.LayerInfo, layers []create.LayerInfo) error {
		layers = append(layers, extra...)
		return next(modelName, config, layers)
	}
}

func draftMetadata(draftDir string) (*model.Draft, error) {
	configPath := filepath.Join(draftDir, "config.json")
	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, fmt.Errorf("failed to read draft config %s: %w", configPath, err)
	}

	var cfg struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse draft config %s: %w", configPath, err)
	}

	arch := ""
	if len(cfg.Architectures) > 0 {
		arch = cfg.Architectures[0]
	}
	if arch == "" {
		arch = cfg.ModelType
	}
	if arch == "" {
		return nil, fmt.Errorf("draft architecture not found in %s", configPath)
	}

	return &model.Draft{
		ModelFormat:  "safetensors",
		Architecture: arch,
		TensorPrefix: "draft.",
		Config:       "draft/config.json",
	}, nil
}

func createModelFromBaseWithDraft(opts CreateOptions, draftLayers []create.LayerInfo, progressFn func(string)) error {
	progressFn(fmt.Sprintf("loading base model %s", opts.ModelDir))
	baseManifest, err := imagemanifest.LoadManifest(opts.ModelDir)
	if err != nil {
		return err
	}

	baseConfig, err := readConfigV2(baseManifest)
	if err != nil {
		return err
	}
	opts.BaseConfig = baseConfig

	configLayer := baseManifest.GetConfigLayer("config.json")
	if configLayer == nil {
		return fmt.Errorf("base model %s does not contain config.json", opts.ModelDir)
	}

	layers := make([]create.LayerInfo, 0, len(baseManifest.Manifest.Layers)+len(draftLayers))
	for _, layer := range baseManifest.Manifest.Layers {
		layers = append(layers, create.LayerInfo{
			Digest:    layer.Digest,
			Size:      layer.Size,
			MediaType: layer.MediaType,
			Name:      layer.Name,
		})
	}
	layers = append(layers, draftLayers...)

	progressFn(fmt.Sprintf("writing manifest for %s", opts.ModelName))
	return newManifestWriter(opts, baseConfig.Capabilities, baseConfig.Parser, baseConfig.Renderer)(
		opts.ModelName,
		create.LayerInfo{
			Digest:    configLayer.Digest,
			Size:      configLayer.Size,
			MediaType: configLayer.MediaType,
			Name:      configLayer.Name,
		},
		layers,
	)
}

func readConfigV2(m *imagemanifest.ModelManifest) (*model.ConfigV2, error) {
	data, err := os.ReadFile(m.BlobPath(m.Manifest.Config.Digest))
	if err != nil {
		return nil, fmt.Errorf("failed to read base config: %w", err)
	}

	var cfg model.ConfigV2
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed to parse base config: %w", err)
	}
	return &cfg, nil
}

func readHFGenerationDefaults(modelDir string) (model.GenerationDefaults, error) {
	data, err := os.ReadFile(filepath.Join(modelDir, "generation_config.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	} else if err != nil {
		return nil, err
	}

	return model.ParseHFGenerationDefaults(data)
}

// ImportSafetensorsFromDirectory registers an MLX-native safetensors model from a
// local directory (e.g. LM Studio cache) without GGUF conversion.
//
// Why no GGUF path: LM Studio MLX checkpoints use dtypes and layouts (e.g. U32) that
// safetensors→GGUF conversion rejects. Native CreateSafetensorsModel repacks into
// zerollama tensor blobs the mlxrunner already understands.
func ImportSafetensorsFromDirectory(modelName, modelDir string, fn func(status string)) error {
	if !create.IsSafetensorsModelDir(modelDir) {
		return fmt.Errorf("%s is not a safetensors model directory", modelDir)
	}

	opts := CreateOptions{
		ModelName: modelName,
		ModelDir:  modelDir,
	}

	capabilities := inferSafetensorsCapabilities(modelDir)
	parserName := getParserName(modelDir)
	rendererName := getRendererName(modelDir)

	return create.CreateSafetensorsModel(
		modelName, modelDir, "",
		newLayerCreator(), newTensorLayerCreator(),
		newManifestWriter(opts, capabilities, parserName, rendererName),
		fn,
		newPackedTensorLayerCreator(),
	)
}

func inferSafetensorsCapabilities(modelDir string) []string {
	if caps, err := create.SourceCapabilities(modelDir); err == nil && len(caps) > 0 {
		return caps
	}

	capabilities := []string{"completion"}

	// Qwen3.5 multimodal checkpoints use ConditionalGeneration architectures.
	if supportsVision(modelDir) {
		capabilities = append(capabilities, "vision")
	}

	if supportsAudio(modelDir) {
		capabilities = append(capabilities, "audio")
	}

	if supportsThinking(modelDir) {
		capabilities = append(capabilities, "thinking")
	}

	return capabilities
}

// newLayerCreator returns a LayerCreator callback for creating config/JSON layers.
func newLayerCreator() create.LayerCreator {
	return func(r io.Reader, mediaType, name string) (create.LayerInfo, error) {
		layer, err := manifest.NewLayer(r, mediaType)
		if err != nil {
			return create.LayerInfo{}, err
		}

		return create.LayerInfo{
			Digest:    layer.Digest,
			Size:      layer.Size,
			MediaType: layer.MediaType,
			Name:      name,
		}, nil
	}
}

// newTensorLayerCreator returns a QuantizingTensorLayerCreator callback for creating tensor layers.
// When quantize is non-empty, returns multiple layers (weight + scales + optional qbias).
func newTensorLayerCreator() create.QuantizingTensorLayerCreator {
	return func(r io.Reader, name, dtype string, shape []int32, quantize string) ([]create.LayerInfo, error) {
		if quantize != "" {
			return createQuantizedLayers(r, name, dtype, shape, quantize)
		}
		return createUnquantizedLayer(r, name)
	}
}

// createQuantizedLayers quantizes a tensor and returns a single combined layer.
// The combined blob contains data, scale, and optional bias tensors with metadata.
func createQuantizedLayers(r io.Reader, name, dtype string, shape []int32, quantize string) ([]create.LayerInfo, error) {
	if !QuantizeSupported() {
		return nil, fmt.Errorf("quantization requires MLX support")
	}

	// Quantize the tensor into a single combined blob
	blobData, err := quantizeTensor(r, name, dtype, shape, quantize)
	if err != nil {
		return nil, fmt.Errorf("failed to quantize %s: %w", name, err)
	}

	// Create single layer for the combined blob
	layer, err := manifest.NewLayer(bytes.NewReader(blobData), manifest.MediaTypeImageTensor)
	if err != nil {
		return nil, err
	}

	return []create.LayerInfo{
		{
			Digest:    layer.Digest,
			Size:      layer.Size,
			MediaType: layer.MediaType,
			Name:      name,
		},
	}, nil
}

// createUnquantizedLayer creates a single tensor layer without quantization.
func createUnquantizedLayer(r io.Reader, name string) ([]create.LayerInfo, error) {
	layer, err := manifest.NewLayer(r, manifest.MediaTypeImageTensor)
	if err != nil {
		return nil, err
	}

	return []create.LayerInfo{
		{
			Digest:    layer.Digest,
			Size:      layer.Size,
			MediaType: layer.MediaType,
			Name:      name,
		},
	}, nil
}

// newPackedTensorLayerCreator returns a PackedTensorLayerCreator callback for
// creating packed multi-tensor blob layers (used for expert groups).
func newPackedTensorLayerCreator() create.PackedTensorLayerCreator {
	return func(groupName string, tensors []create.PackedTensorInput) (create.LayerInfo, error) {
		// Check if any tensor in the group needs quantization
		hasQuantize := false
		for _, t := range tensors {
			if t.Quantize != "" {
				hasQuantize = true
				break
			}
		}

		var blobReader io.Reader
		if hasQuantize {
			if !QuantizeSupported() {
				return create.LayerInfo{}, fmt.Errorf("quantization requires MLX support")
			}
			blobData, err := quantizePackedGroup(groupName, tensors)
			if err != nil {
				return create.LayerInfo{}, fmt.Errorf("failed to quantize packed group %s: %w", groupName, err)
			}
			blobReader = bytes.NewReader(blobData)
		} else {
			// Build unquantized packed blob using streaming reader
			// Extract raw tensor data from safetensors-wrapped readers
			var tds []*safetensors.TensorData
			for _, t := range tensors {
				rawData, err := safetensors.ExtractRawFromSafetensors(t.Reader)
				if err != nil {
					return create.LayerInfo{}, fmt.Errorf("failed to extract tensor %s: %w", t.Name, err)
				}
				td := safetensors.NewTensorDataFromBytes(t.Name, t.Dtype, t.Shape, rawData)
				tds = append(tds, td)
			}
			blobReader = safetensors.BuildPackedSafetensorsReader(tds)
		}

		layer, err := manifest.NewLayer(blobReader, manifest.MediaTypeImageTensor)
		if err != nil {
			return create.LayerInfo{}, err
		}

		return create.LayerInfo{
			Digest:    layer.Digest,
			Size:      layer.Size,
			MediaType: layer.MediaType,
			Name:      groupName,
		}, nil
	}
}

// newManifestWriter returns a ManifestWriter callback for writing the model manifest.
func newManifestWriter(opts CreateOptions, capabilities []string, parserName, rendererName string) create.ManifestWriter {
	return func(modelName string, config create.LayerInfo, layers []create.LayerInfo) error {
		name := model.ParseName(modelName)
		if !name.IsValid() {
			return fmt.Errorf("invalid model name: %s", modelName)
		}

		// TODO: find a better way to detect image input support
		// For now, hardcode Flux2KleinPipeline as supporting vision (image input)
		caps := capabilities
		modelIndex := filepath.Join(opts.ModelDir, "model_index.json")
		if data, err := os.ReadFile(modelIndex); err == nil {
			var cfg struct {
				ClassName string `json:"_class_name"`
			}
			if json.Unmarshal(data, &cfg) == nil && cfg.ClassName == "Flux2KleinPipeline" {
				caps = append(caps, "vision")
			}
		}

		// Create config blob with version requirement
		configData := model.ConfigV2{}
		if opts.BaseConfig != nil {
			configData = *opts.BaseConfig
		}
		configData.ModelFormat = "safetensors"
		if opts.LinkDir {
			abs, err := filepath.Abs(opts.ModelDir)
			if err != nil {
				return fmt.Errorf("resolve source_dir: %w", err)
			}
			configData.SourceDir = abs
			if configData.FileType == "" {
				configData.FileType = "linked"
			}
		}
		if opts.Quantize != "" || configData.FileType == "" {
			configData.FileType = strings.ToLower(strings.TrimSpace(opts.Quantize))
		}
		configData.Capabilities = caps
		if slices.Contains(caps, "embedding") {
			if _, embedLen, ctxLen, err := create.EmbeddingManifestCaps(opts.ModelDir); err == nil {
				configData.EmbedLen = embedLen
				configData.ContextLen = ctxLen
			}
		}
		configData.Requires = MinOllamaVersion
		configData.Parser = resolveParserName(opts.Modelfile, parserName)
		configData.Renderer = resolveRendererName(opts.Modelfile, rendererName)
		if slices.Contains(caps, "completion") {
			defaults, err := readHFGenerationDefaults(opts.ModelDir)
			if err != nil {
				return fmt.Errorf("failed to read generation_config.json: %w", err)
			}
			if len(defaults) > 0 {
				configData.GenerationDefaults = defaults
			}
		}
		if opts.Modelfile != nil && opts.Modelfile.Draft != "" {
			draft, err := draftMetadata(opts.Modelfile.Draft)
			if err != nil {
				return err
			}
			configData.Draft = draft
		}
		configJSON, err := json.Marshal(configData)
		if err != nil {
			return fmt.Errorf("failed to marshal config: %w", err)
		}

		// Create config layer blob
		configLayer, err := manifest.NewLayer(bytes.NewReader(configJSON), "application/vnd.docker.container.image.v1+json")
		if err != nil {
			return fmt.Errorf("failed to create config layer: %w", err)
		}

		// Convert LayerInfo to manifest.Layer
		manifestLayers := make([]manifest.Layer, 0, len(layers))
		for _, l := range layers {
			manifestLayers = append(manifestLayers, manifest.Layer{
				MediaType: l.MediaType,
				Digest:    l.Digest,
				Size:      l.Size,
				Name:      l.Name,
			})
		}

		// Add Modelfile layers if present
		if opts.Modelfile != nil {
			modelfileLayers, err := createModelfileLayers(opts.Modelfile)
			if err != nil {
				return err
			}
			manifestLayers = append(manifestLayers, modelfileLayers...)
		}

		return manifest.WriteManifest(name, configLayer, manifestLayers)
	}
}

func resolveParserName(mf *ModelfileConfig, inferred string) string {
	if mf != nil && mf.Parser != "" {
		return mf.Parser
	}

	return inferred
}

func resolveRendererName(mf *ModelfileConfig, inferred string) string {
	if mf != nil && mf.Renderer != "" {
		return mf.Renderer
	}

	return inferred
}

// createModelfileLayers creates layers for template, system, and license from Modelfile config.
func createModelfileLayers(mf *ModelfileConfig) ([]manifest.Layer, error) {
	var layers []manifest.Layer

	if mf.Template != "" {
		layer, err := manifest.NewLayer(bytes.NewReader([]byte(mf.Template)), "application/vnd.ollama.image.template")
		if err != nil {
			return nil, fmt.Errorf("failed to create template layer: %w", err)
		}
		layers = append(layers, layer)
	}

	if mf.System != "" {
		layer, err := manifest.NewLayer(bytes.NewReader([]byte(mf.System)), "application/vnd.ollama.image.system")
		if err != nil {
			return nil, fmt.Errorf("failed to create system layer: %w", err)
		}
		layers = append(layers, layer)
	}

	if mf.License != "" {
		layer, err := manifest.NewLayer(bytes.NewReader([]byte(mf.License)), "application/vnd.ollama.image.license")
		if err != nil {
			return nil, fmt.Errorf("failed to create license layer: %w", err)
		}
		layers = append(layers, layer)
	}

	if len(mf.Parameters) > 0 {
		var b bytes.Buffer
		if err := json.NewEncoder(&b).Encode(mf.Parameters); err != nil {
			return nil, fmt.Errorf("failed to encode parameters: %w", err)
		}

		layer, err := manifest.NewLayer(&b, "application/vnd.ollama.image.params")
		if err != nil {
			return nil, fmt.Errorf("failed to create params layer: %w", err)
		}
		layers = append(layers, layer)
	}

	return layers, nil
}

// supportsThinking checks if the model supports thinking mode based on its architecture.
// This reads the config.json from the model directory and checks the architectures field.
func supportsThinking(modelDir string) bool {
	configPath := filepath.Join(modelDir, "config.json")
	data, err := os.ReadFile(configPath)
	if err != nil {
		return false
	}

	var cfg struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}

	// Check architectures that support thinking
	thinkingArchitectures := []string{
		"glm4moe",  // GLM-4 MoE models
		"deepseek", // DeepSeek models
		"qwen3",    // Qwen3 models
	}

	// Check the architecture list
	for _, arch := range cfg.Architectures {
		archLower := strings.ToLower(arch)
		for _, thinkArch := range thinkingArchitectures {
			if strings.Contains(archLower, thinkArch) {
				return true
			}
		}
	}

	// Also check model_type
	if cfg.ModelType != "" {
		typeLower := strings.ToLower(cfg.ModelType)
		for _, thinkArch := range thinkingArchitectures {
			if strings.Contains(typeLower, thinkArch) {
				return true
			}
		}
	}

	return false
}

// supportsVision checks if the model has a vision encoder by looking for
// vision_config in config.json.
func supportsVision(modelDir string) bool {
	data, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return false
	}

	var cfg struct {
		VisionConfig *map[string]any `json:"vision_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}

	return cfg.VisionConfig != nil
}

func supportsAudio(modelDir string) bool {
	data, err := os.ReadFile(filepath.Join(modelDir, "config.json"))
	if err != nil {
		return false
	}

	var cfg struct {
		AudioConfig *map[string]any `json:"audio_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return false
	}

	return cfg.AudioConfig != nil
}

func isQwen35Family(s string) bool {
	s = strings.ToLower(s)
	return strings.Contains(s, "qwen3_5") || strings.Contains(s, "qwen3next")
}

func readChatTemplate(modelDir string) string {
	if data, err := os.ReadFile(filepath.Join(modelDir, "tokenizer_config.json")); err == nil {
		var cfg struct {
			ChatTemplate string `json:"chat_template"`
		}
		if json.Unmarshal(data, &cfg) == nil && cfg.ChatTemplate != "" {
			if stub, ok := convert.ChatTemplateIncludeStubPath(cfg.ChatTemplate); ok {
				if data, err := os.ReadFile(filepath.Join(modelDir, stub)); err == nil {
					return string(data)
				}
			} else {
				return cfg.ChatTemplate
			}
		}
	}
	if data, err := os.ReadFile(filepath.Join(modelDir, "chat_template.jinja")); err == nil {
		return string(data)
	}
	return ""
}

func qwen35RendererName(modelDir string) string {
	template := readChatTemplate(modelDir)
	if strings.Contains(template, "resolved_reasoning_effort") &&
		strings.Contains(template, "preserve_thinking") {
		return "qwen3.8"
	}
	return "qwen3.5"
}

func lagunaRendererParserName(modelDir string) string {
	const poolsideV1Marker = "laguna_glm_thinking_v8"
	if strings.Contains(readChatTemplate(modelDir), poolsideV1Marker) {
		return "poolside-v1"
	}
	if data, err := os.ReadFile(filepath.Join(modelDir, "chat_template.jinja")); err == nil &&
		strings.Contains(string(data), poolsideV1Marker) {
		return "poolside-v1"
	}
	return "laguna"
}

func nemotronRendererParserName(modelDir string) string {
	const v35Marker = "{reasoning effort: efficient}"
	if data, err := os.ReadFile(filepath.Join(modelDir, "chat_template.jinja")); err == nil &&
		strings.Contains(string(data), v35Marker) {
		return "nemotron-3.5-nano"
	}
	if strings.Contains(readChatTemplate(modelDir), v35Marker) {
		return "nemotron-3.5-nano"
	}
	return "nemotron-3-nano"
}

func parserNameForIdentifier(modelDir, s string) string {
	s = strings.ToLower(s)
	switch {
	case strings.HasPrefix(s, "museglimmer") || s == "muse_glimmer":
		return "glimmer"
	case strings.Contains(s, "laguna"):
		return lagunaRendererParserName(modelDir)
	case strings.Contains(s, "cohere2moe") || strings.Contains(s, "cohere2_moe"):
		return "cohere"
	case strings.Contains(s, "glm4") || strings.Contains(s, "glm-4"):
		return "glm-4.7"
	case strings.Contains(s, "deepseek"):
		return "deepseek3"
	case strings.Contains(s, "gemma4"):
		return "gemma4"
	case isQwen35Family(s):
		return "qwen3.5"
	case strings.Contains(s, "qwen3"):
		return "qwen3"
	case strings.Contains(s, "nemotronh") || strings.Contains(s, "nemotron_h"):
		return nemotronRendererParserName(modelDir)
	case strings.Contains(s, "bailing"), strings.Contains(s, "raon1"), strings.Contains(s, "raon_1"):
		return "qwen3-thinking"
	case strings.Contains(s, "inkling2"):
		return "inkling"
	default:
		return ""
	}
}

func rendererNameForIdentifier(modelDir, s string) string {
	s = strings.ToLower(s)
	switch {
	case s == "cleffordecision":
		return "clef"
	case s == "strandsdeciderfordecision":
		return "strands"
	case s == "layafordecision":
		return ""
	case strings.HasPrefix(s, "museglimmer") || s == "muse_glimmer":
		return "glimmer"
	case strings.Contains(s, "laguna"):
		return lagunaRendererParserName(modelDir)
	case strings.Contains(s, "cohere2moe") || strings.Contains(s, "cohere2_moe"):
		return "cohere"
	case strings.Contains(s, "gemma4"):
		return "gemma4"
	case strings.Contains(s, "glm4") || strings.Contains(s, "glm-4"):
		return "glm-4.7"
	case strings.Contains(s, "deepseek"):
		return "deepseek3.1"
	case isQwen35Family(s):
		return qwen35RendererName(modelDir)
	case strings.Contains(s, "qwen3"):
		return "qwen3-coder"
	case strings.Contains(s, "nemotronh") || strings.Contains(s, "nemotron_h"):
		return nemotronRendererParserName(modelDir)
	case strings.Contains(s, "bailing"):
		return "bailing"
	case strings.Contains(s, "raon1"), strings.Contains(s, "raon_1"):
		return "raon"
	case strings.Contains(s, "inkling2"):
		return "inkling"
	default:
		return ""
	}
}

// getParserName returns the parser name for a model based on its architecture.
func getParserName(modelDir string) string {
	configPath := filepath.Join(modelDir, "config.json")
	data, err := os.ReadFile(configPath)
	if err != nil {
		return ""
	}

	var cfg struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
		LLMConfig     struct {
			ModelType string `json:"model_type"`
		} `json:"llm_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}

	for _, arch := range cfg.Architectures {
		if name := parserNameForIdentifier(modelDir, arch); name != "" {
			return name
		}
	}
	for _, modelType := range []string{cfg.ModelType, cfg.LLMConfig.ModelType} {
		if name := parserNameForIdentifier(modelDir, modelType); name != "" {
			return name
		}
	}

	return ""
}

// getRendererName returns the renderer name for a model based on its architecture.
func getRendererName(modelDir string) string {
	configPath := filepath.Join(modelDir, "config.json")
	data, err := os.ReadFile(configPath)
	if err != nil {
		return ""
	}

	var cfg struct {
		Architectures []string `json:"architectures"`
		ModelType     string   `json:"model_type"`
		LLMConfig     struct {
			ModelType string `json:"model_type"`
		} `json:"llm_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return ""
	}

	for _, arch := range cfg.Architectures {
		if name := rendererNameForIdentifier(modelDir, arch); name != "" {
			return name
		}
	}
	for _, modelType := range []string{cfg.ModelType, cfg.LLMConfig.ModelType} {
		if name := rendererNameForIdentifier(modelDir, modelType); name != "" {
			return name
		}
	}

	return ""
}
