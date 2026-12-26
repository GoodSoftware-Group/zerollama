package server

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"log/slog"
	"math"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/fs/gguf"
	"github.com/ollama/ollama/manifest"
	"github.com/ollama/ollama/model/parsers"
	"github.com/ollama/ollama/parser"
	"github.com/ollama/ollama/server/remotestore"
	"github.com/ollama/ollama/template"
	"github.com/ollama/ollama/thinking"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/imagegen/transfer"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
	"golang.org/x/sync/singleflight"
)

// Blobs newer than this may belong to another process that has not written its
// manifest yet. They become eligible for the normal mark-and-sweep pass later.
const layerPruneGracePeriod = time.Hour

var (
	errCapabilities         = errors.New("does not support")
	errCapabilityCompletion = errors.New("completion")
	errCapabilityTools      = errors.New("tools")
	errCapabilityInsert     = errors.New("insert")
	errCapabilityVision     = errors.New("vision")
	errCapabilityAudio      = errors.New("audio")
	errCapabilityEmbedding  = errors.New("embedding")
	errCapabilityThinking   = errors.New("thinking")
	errCapabilityImage      = errors.New("image generation")
	errCapabilitySpeech     = errors.New("speech")
	errCapabilityVideo      = errors.New("video")
	errCapabilityVideoGen   = errors.New("video generation")
	errCapabilityDecision   = errors.New("decision")
	errInsecureProtocol     = errors.New("insecure protocol http")
)

var pullModelGroup singleflight.Group

type registryOptions struct {
	Insecure bool
	Username string
	Password string
	Token    string
	HFSource string // huggingface:// URI when pull name is a local tag

	CheckRedirect func(req *http.Request, via []*http.Request) error
}

type Model struct {
	Name               string `json:"name"`
	Config             model.ConfigV2
	ShortName          string
	ModelPath          string
	DraftPath          string
	EmbeddedMTP        bool
	HasMTPCompanion    bool
	ParentModel        string
	HasChatTemplate    bool
	HasGoTemplate      bool
	PreferChatTemplate bool
	AdapterPaths       []string
	ProjectorPaths     []string
	System             string
	License            []string
	Digest             string
	// WeightBlobDigest is the primary GGUF layer digest (sha256-…). Neuron
	// catalog, atlas, and residual-median paths key off this, not the manifest digest.
	WeightBlobDigest string
	Options          map[string]any
	// GenerationDefaults are model-authored sampler defaults from GGUF
	// general.sampling.* or persisted ConfigV2.generation_defaults (HF create).
	// Applied after server defaults and before GenSampling / Modelfile PARAMETER.
	GenerationDefaults model.GenerationDefaults
	Messages           []api.Message

	Template *template.Template

	// GenSampling is HF generation_config.json sampling for MLX (mlx-serve).
	// Applied after GenerationDefaults and before Modelfile PARAMETER / request options.
	GenSampling       map[string]any `json:"-"`
	genSamplingLoaded bool

	// BlobDigests are content-addressed layer digests (sha256-…) collected during
	// GetModel. Why: scheduler Pin/Unpin needs digests without re-parsing the
	// manifest after runner.model is nil'd on unload.
	BlobDigests []string `json:"-"`

	// metadata is the persisted GGUF KV extract for the primary weights blob (#17858).
	metadata ggufMetadata
}

func (m *Model) IsMLX() bool {
	return m.Config.ModelFormat == "safetensors"
}

func generationDefaultsFromGGUF(f *gguf.File) model.GenerationDefaults {
	return model.ParseGGUFGenerationDefaults(
		func(key string) (int64, bool) {
			return ggufIntGenerationDefault(f.KeyValue(key))
		},
		func(key string) (float64, bool) {
			return ggufFloatGenerationDefault(f.KeyValue(key))
		},
	)
}

func generationDefaultsFromGGMLKV(kv ggml.KV) model.GenerationDefaults {
	return model.ParseGGUFGenerationDefaults(
		func(key string) (int64, bool) {
			return ggmlIntGenerationDefault(kv.Value(key))
		},
		func(key string) (float64, bool) {
			return ggmlFloatGenerationDefault(kv.Value(key))
		},
	)
}

func ggufIntGenerationDefault(kv gguf.KeyValue) (int64, bool) {
	if value, ok := kv.IntOK(); ok {
		return value, true
	}
	if value, ok := kv.UintOK(); ok {
		if value > math.MaxInt64 {
			return 0, false
		}
		return int64(value), true
	}
	if value, ok := kv.FloatOK(); ok {
		// Match api.Options.FromMap; rounding may be better for near-integers.
		return int64(value), true
	}
	return 0, false
}

func ggufFloatGenerationDefault(kv gguf.KeyValue) (float64, bool) {
	if value, ok := kv.FloatOK(); ok {
		return value, true
	}
	if value, ok := kv.IntOK(); ok {
		return float64(value), true
	}
	if value, ok := kv.UintOK(); ok {
		return float64(value), true
	}
	return 0, false
}

func ggmlIntGenerationDefault(v any) (int64, bool) {
	switch n := v.(type) {
	case int:
		return int64(n), true
	case int8:
		return int64(n), true
	case int16:
		return int64(n), true
	case int32:
		return int64(n), true
	case int64:
		return n, true
	case uint8:
		return int64(n), true
	case uint16:
		return int64(n), true
	case uint32:
		return int64(n), true
	case uint64:
		if n > math.MaxInt64 {
			return 0, false
		}
		return int64(n), true
	case float32:
		return int64(n), true
	case float64:
		return int64(n), true
	default:
		return 0, false
	}
}

func ggmlFloatGenerationDefault(v any) (float64, bool) {
	switch n := v.(type) {
	case float32:
		return float64(n), true
	case float64:
		return n, true
	case int:
		return float64(n), true
	case int8:
		return float64(n), true
	case int16:
		return float64(n), true
	case int32:
		return float64(n), true
	case int64:
		return float64(n), true
	case uint8:
		return float64(n), true
	case uint16:
		return float64(n), true
	case uint32:
		return float64(n), true
	case uint64:
		return float64(n), true
	default:
		return 0, false
	}
}

// Capabilities returns the capabilities that the model supports
// ggufCapabilityFlags are the GGUF keys Capabilities reads from the model file.
type ggufCapabilityFlags struct {
	embedding, decision, vision, audio bool
	rerank                             bool // pooling_type == RANK (llama.cpp enum 4)
	llamaASR                           bool // parakeet / nemotron_transcribe projector or architecture
	mtmd                               model.MTMDRole
}

type ggufCapabilityKey struct {
	path        string
	size, mtime int64
}

// ggufCapabilityCache memoises ggufCapabilityFlagsFor.
//
// WHY: Capabilities runs on every scheduled request (CheckCapabilities) and gguf.Open
// reads the whole KV section — 150k vocab strings included — just to test four keys:
// ~17.5 ms per call for qwen3:8b, ~6.5 ms for Laya (docs/design/surfaces/auto-router-findings.md
// Finding 22). Size + mtime re-validate, so a rewritten file is read again.
var ggufCapabilityCache struct {
	sync.Mutex
	m map[ggufCapabilityKey]ggufCapabilityFlags
}

const ggufCapabilityCacheMax = 256

func ggufCapabilityFlagsFor(path string) (ggufCapabilityFlags, error) {
	st, err := os.Stat(path)
	if err != nil {
		return ggufCapabilityFlags{}, err
	}
	key := ggufCapabilityKey{path, st.Size(), st.ModTime().UnixNano()}
	ggufCapabilityCache.Lock()
	flags, ok := ggufCapabilityCache.m[key]
	ggufCapabilityCache.Unlock()
	if ok {
		return flags, nil
	}

	f, err := gguf.Open(path)
	if err != nil {
		return ggufCapabilityFlags{}, err
	}
	defer f.Close()
	dt := f.KeyValue("decision.type")
	pool := f.KeyValue("pooling_type")
	llamaASR := false
	var mtmd model.MTMDRole
	for _, kv := range f.KeyValues() {
		if model.LlamaASRKV(kv.Key, kv.String()) {
			llamaASR = true
		}
		mtmd = mtmd.Merge(model.ClassifyMTMDKV(kv.Key, kv.String()))
	}
	flags = ggufCapabilityFlags{
		embedding: pool.Valid(),
		rerank:    pool.Valid() && pool.Uint() == 4, // llama.cpp pooling.TypeRANK
		decision:  dt.Valid() && strings.TrimSpace(dt.String()) != "",
		vision:    f.KeyValue("vision.block_count").Valid() || mtmd.Vision,
		audio:     f.KeyValue("audio.block_count").Valid() || llamaASR || mtmd.Audio,
		llamaASR:  llamaASR,
		mtmd:      mtmd,
	}

	ggufCapabilityCache.Lock()
	if ggufCapabilityCache.m == nil || len(ggufCapabilityCache.m) >= ggufCapabilityCacheMax {
		ggufCapabilityCache.m = make(map[ggufCapabilityKey]ggufCapabilityFlags)
	}
	ggufCapabilityCache.m[key] = flags
	ggufCapabilityCache.Unlock()
	return flags, nil
}

func (m *Model) Capabilities() []model.Capability {
	capabilities := []model.Capability{}

	if m.ModelPath != "" {
		flags, err := ggufCapabilityFlagsFor(m.ModelPath)
		if err == nil {
			if flags.embedding {
				capabilities = append(capabilities, model.CapabilityEmbedding)
			} else {
				// If no embedding is specified, we assume the model supports completion
				capabilities = append(capabilities, model.CapabilityCompletion)
			}
			// Clef (and other joint-head) GGUFs advertise {arch}.decision.type.
			if flags.decision {
				capabilities = append(capabilities, model.CapabilityDecision)
			}
			if flags.vision {
				capabilities = append(capabilities, model.CapabilityVision)
				capabilities = append(capabilities, model.CapabilityVideo)
			}
			if flags.audio {
				capabilities = append(capabilities, model.CapabilityAudio)
			}
		} else {
			if errors.Is(err, os.ErrNotExist) {
				slog.Warn("couldn't open model file", "model", m.Name, "error", err)
			} else {
				slog.Error("couldn't open model file", "model", m.Name, "error", err)
			}
		}
	}

	// Also include capabilities from the model config (e.g. vision capability
	// set during creation for MLX/safetensors models).
	if len(m.Config.Capabilities) > 0 {
		for _, c := range m.Config.Capabilities {
			cap := model.Capability(c)
			if !slices.Contains(capabilities, cap) {
				capabilities = append(capabilities, cap)
			}
			if cap == model.CapabilityVision && !slices.Contains(capabilities, model.CapabilityVideo) {
				capabilities = append(capabilities, model.CapabilityVideo)
			}
		}
	}

	if m.Config.ModalityBackends != nil {
		if b := m.Config.ModalityBackends[model.ModalitySpeech]; b != "" && !slices.Contains(capabilities, model.CapabilitySpeech) {
			capabilities = append(capabilities, model.CapabilitySpeech)
		}
		if b := m.Config.ModalityBackends[model.ModalityVideoGeneration]; b != "" && !slices.Contains(capabilities, model.CapabilityVideoGen) {
			capabilities = append(capabilities, model.CapabilityVideoGen)
		}
		// Whisper (and other) STT backends are config-only — surface audio so /api/tags
		// and show do not report "unknown capabilities".
		if b := m.Config.ModalityBackends[model.ModalityTranscribe]; b != "" && !slices.Contains(capabilities, model.CapabilityAudio) {
			capabilities = append(capabilities, model.CapabilityAudio)
		}
	}
	if modelUsesLlamaASR(m) && !slices.Contains(capabilities, model.CapabilityAudio) {
		capabilities = append(capabilities, model.CapabilityAudio)
	}
	capabilities = applyProjectorCapabilities(capabilities, m)
	if modelMTMDRole(m).Speech && !slices.Contains(capabilities, model.CapabilitySpeech) {
		capabilities = append(capabilities, model.CapabilitySpeech)
	}

	if len(capabilities) == 0 {
		slog.Warn("unknown capabilities for model", "model", m.Name)
	}

	if m.Template == nil {
		return capabilities
	}

	builtinParser := parsers.ParserForName(resolveParserName(m))
	// Check for tools capability
	v, err := m.Template.Vars()
	if err != nil {
		slog.Warn("model template contains errors", "error", err)
	}
	family := m.PrimaryFamily()
	if isGptOSSFamily(family) || isGptOSSFamily(m.Config.ModelFamily) {
		capabilities = append(capabilities, model.CapabilityTools)
	} else if slices.Contains(v, "tools") || (builtinParser != nil && builtinParser.HasToolSupport()) {
		capabilities = append(capabilities, model.CapabilityTools)
	}

	// Check for insert capability
	if slices.Contains(v, "suffix") || m.IsMLX() {
		capabilities = append(capabilities, model.CapabilityInsert)
	}

	// Skip the thinking check if it's already set
	if slices.Contains(capabilities, "thinking") {
		return capabilities
	}

	// Check for thinking capability
	openingTag, closingTag := thinking.InferTags(m.Template.Template)
	hasTags := openingTag != "" && closingTag != ""
	isGptoss := isGptOSSFamily(family) || isGptOSSFamily(m.Config.ModelFamily)
	isQwen35 := slices.Contains([]string{"qwen35", "qwen35moe"}, family)
	if hasTags || isGptoss || isQwen35 || (builtinParser != nil && builtinParser.HasThinkingSupport()) {
		capabilities = append(capabilities, model.CapabilityThinking)
	}

	// Temporary workaround — suppress vision/audio for gemma4 MLX models
	// until multimodal runtime pipeline lands. Remove when imageproc.go is wired up.
	if m.Config.ModelFormat == "safetensors" && isGemma4Renderer(m.Config.Renderer) {
		capabilities = slices.DeleteFunc(capabilities, func(c model.Capability) bool {
			return c == model.CapabilityVision || c == model.CapabilityVideo || c == "audio"
		})
	}

	return capabilities
}

// publicCapabilities limits decision models to decision and explicitly declared
// vision support. Serving still uses Capabilities so schedule/CheckCapabilities
// see the full set.
func (m *Model) publicCapabilities() []model.Capability {
	capabilities := m.Capabilities()
	if slices.Contains(capabilities, model.CapabilityDecision) {
		public := []model.Capability{model.CapabilityDecision}
		if slices.Contains(m.Config.Capabilities, "vision") && slices.Contains(capabilities, model.CapabilityVision) {
			public = append(public, model.CapabilityVision)
		}
		return public
	}
	return capabilities
}

// CheckCapabilities checks if the model has the specified capabilities returning an error describing
// any missing or unknown capabilities
func (m *Model) CheckCapabilities(want ...model.Capability) error {
	available := m.Capabilities()
	var errs []error

	// Map capabilities to their corresponding error
	capToErr := map[model.Capability]error{
		model.CapabilityCompletion: errCapabilityCompletion,
		model.CapabilityTools:      errCapabilityTools,
		model.CapabilityInsert:     errCapabilityInsert,
		model.CapabilityVision:     errCapabilityVision,
		model.CapabilityAudio:      errCapabilityAudio,
		model.CapabilityEmbedding:  errCapabilityEmbedding,
		model.CapabilityThinking:   errCapabilityThinking,
		model.CapabilityImage:      errCapabilityImage,
		model.CapabilitySpeech:     errCapabilitySpeech,
		model.CapabilityVideo:      errCapabilityVideo,
		model.CapabilityVideoGen:   errCapabilityVideoGen,
		model.CapabilityDecision:   errCapabilityDecision,
	}

	for _, cap := range want {
		err, ok := capToErr[cap]
		if !ok {
			slog.Error("unknown capability", "capability", cap)
			return fmt.Errorf("unknown capability: %s", cap)
		}

		if !slices.Contains(available, cap) {
			errs = append(errs, err)
		}
	}

	var err error
	if len(errs) > 0 {
		err = fmt.Errorf("%w %w", errCapabilities, errors.Join(errs...))
	}

	if slices.Contains(errs, errCapabilityThinking) {
		if m.Config.ModelFamily == "qwen3" || model.ParseName(m.Name).Model == "deepseek-r1" {
			// append a message to the existing error
			return fmt.Errorf("%w. Pull the model again to get the latest version with full thinking support", err)
		}
	}

	return err
}

// textSurfaceWrongModalityMessage is mlx-serve's named 400: a non-text model on
// chat/generate names the kind and the endpoint that does serve it.
func textSurfaceWrongModalityMessage(m *Model, name, surface string) string {
	fallback := fmt.Sprintf("%q does not support %s", name, surface)
	if m == nil {
		return fallback
	}
	caps := m.Capabilities()
	if slices.Contains(caps, model.CapabilityCompletion) {
		return fallback
	}
	if slices.Contains(caps, model.CapabilityEmbedding) {
		return fmt.Sprintf("%q is an embedding model; use POST /api/embed or POST /v1/embeddings", name)
	}
	if slices.Contains(caps, model.CapabilityImage) {
		return fmt.Sprintf("%q is an image model; use POST /v1/images/generations or POST /api/generate", name)
	}
	if slices.Contains(caps, model.CapabilitySpeech) {
		return fmt.Sprintf("%q is a speech model; use POST /v1/audio/speech", name)
	}
	if slices.Contains(caps, model.CapabilityVideoGen) {
		return fmt.Sprintf("%q is a video model; use POST /v1/videos", name)
	}
	if slices.Contains(caps, model.CapabilityDecision) {
		return fmt.Sprintf("%q is a decision model; use POST /v1/decisions or POST /v1/systemone", name)
	}
	return fallback
}

func (m *Model) String() string {
	var modelfile parser.Modelfile

	modelfile.Commands = append(modelfile.Commands, parser.Command{
		Name: "model",
		Args: m.ModelPath,
	})

	for _, adapter := range m.AdapterPaths {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "adapter",
			Args: adapter,
		})
	}

	if m.DraftPath != "" {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "draft",
			Args: m.DraftPath,
		})
	}

	for _, projector := range m.ProjectorPaths {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "model",
			Args: projector,
		})
	}

	if m.Template != nil {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "template",
			Args: m.Template.String(),
		})
	}

	if m.System != "" {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "system",
			Args: m.System,
		})
	}

	if m.Config.Renderer != "" {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "renderer",
			Args: m.Config.Renderer,
		})
	}

	if m.Config.Parser != "" {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "parser",
			Args: m.Config.Parser,
		})
	}

	for _, capability := range m.Config.Capabilities {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "capability",
			Args: capability,
		})
	}

	for k, v := range m.Options {
		switch v := v.(type) {
		case []any:
			for _, s := range v {
				modelfile.Commands = append(modelfile.Commands, parser.Command{
					Name: k,
					Args: fmt.Sprintf("%v", s),
				})
			}
		default:
			modelfile.Commands = append(modelfile.Commands, parser.Command{
				Name: k,
				Args: fmt.Sprintf("%v", v),
			})
		}
	}

	for _, license := range m.License {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "license",
			Args: license,
		})
	}

	for _, msg := range m.Messages {
		modelfile.Commands = append(modelfile.Commands, parser.Command{
			Name: "message",
			Args: fmt.Sprintf("%s: %s", msg.Role, msg.Content),
		})
	}

	return modelfile.String()
}

func GetModel(name string) (*Model, error) {
	refreshStoredManifest(model.ParseName(name))
	return inferenceModelCacheDefault.Get(name)
}

func manifestNameParts(n model.Name) (host, ns, modelName, tag string) {
	host, ns, modelName, tag = n.Host, n.Namespace, n.Model, n.Tag
	if host == "" {
		host = "registry.ollama.ai"
	}
	if ns == "" {
		ns = "library"
	}
	if tag == "" {
		tag = "latest"
	}
	return host, ns, modelName, tag
}

// refreshStoredManifest asks storage whether this tag changed. A local file
// that already parses is replaced when the remote bytes differ. Storage being
// down leaves the local tag in place.
func refreshStoredManifest(n model.Name) {
	r := remotestore.Default()
	if r == nil || !r.Enabled() {
		return
	}
	host, ns, modelName, tag := manifestNameParts(n)
	_ = r.RefreshManifest(context.Background(), host, ns, modelName, tag)
}

func loadModelUncached(name string) (*Model, error) {
	n := model.ParseName(name)
	mf, err := manifest.ParseNamedManifest(n)
	if err != nil {
		if r := remotestore.Default(); r != nil && r.Enabled() {
			host, ns, modelName, tag := manifestNameParts(n)
			if _, ferr := r.FetchManifest(context.Background(), host, ns, modelName, tag); ferr == nil {
				mf, err = manifest.ParseNamedManifest(n)
			}
		}
		if err != nil {
			return nil, err
		}
	}

	m := &Model{
		Name:      n.String(),
		ShortName: n.DisplayShortest(),
		Digest:    mf.Digest(),
		Template:  template.DefaultTemplate,
	}

	if mf.Config.Digest != "" {
		filename, err := ensureBlob(mf.Config.Digest, mf.Config.Size)
		if err != nil {
			return nil, err
		}
		m.BlobDigests = append(m.BlobDigests, mf.Config.Digest)

		configFile, err := os.Open(filename)
		if err != nil {
			return nil, err
		}
		defer configFile.Close()

		if err := json.NewDecoder(configFile).Decode(&m.Config); err != nil {
			return nil, err
		}
		m.GenerationDefaults = m.Config.GenerationDefaults
	}

	enrichMLXModelConfig(m)

	var modelLayers []ggufModelLayer

	for _, layer := range mf.Layers {
		filename, err := ensureBlob(layer.Digest, layer.Size)
		if err != nil {
			return nil, err
		}
		m.BlobDigests = append(m.BlobDigests, layer.Digest)

		switch layer.MediaType {
		case "application/vnd.ollama.image.model":
			modelLayers = append(modelLayers, ggufModelLayer{
				digest:   layer.Digest,
				from:     layer.From,
				blobPath: filename,
			})
		case manifest.MediaTypeImageDraft:
			m.DraftPath = filename
		case "application/vnd.ollama.image.embed":
			// Deprecated in versions  > 0.1.2
			// TODO: remove this warning in a future version
			slog.Info("WARNING: model contains embeddings, but embeddings in modelfiles have been deprecated and will be ignored.")
		case "application/vnd.ollama.image.adapter":
			m.AdapterPaths = append(m.AdapterPaths, filename)
		case "application/vnd.ollama.image.projector":
			m.ProjectorPaths = append(m.ProjectorPaths, filename)
		case "application/vnd.ollama.image.prompt",
			"application/vnd.ollama.image.template":
			m.HasGoTemplate = true
			bts, err := os.ReadFile(filename)
			if err != nil {
				return nil, err
			}

			m.Template, err = template.Parse(string(bts))
			if err != nil {
				return nil, err
			}
		case "application/vnd.ollama.image.system":
			bts, err := os.ReadFile(filename)
			if err != nil {
				return nil, err
			}

			m.System = string(bts)
		case "application/vnd.ollama.image.params":
			params, err := os.Open(filename)
			if err != nil {
				return nil, err
			}
			defer params.Close()

			// parse model options parameters into a map so that we can see which fields have been specified explicitly
			if err = json.NewDecoder(params).Decode(&m.Options); err != nil {
				return nil, err
			}
		case "application/vnd.ollama.image.messages":
			msgs, err := os.Open(filename)
			if err != nil {
				return nil, err
			}
			defer msgs.Close()

			if err = json.NewDecoder(msgs).Decode(&m.Messages); err != nil {
				return nil, err
			}
		case "application/vnd.ollama.image.license":
			bts, err := os.ReadFile(filename)
			if err != nil {
				return nil, err
			}
			m.License = append(m.License, string(bts))
		case manifest.MediaTypeImageTensor:
			if TensorNameHasInCheckpointMTP(layer.Name) {
				m.EmbeddedMTP = true
			}
		case "application/vnd.ollama.image.json":
			if layer.Name == "mtp/config.json" {
				m.HasMTPCompanion = true
			}
		}
	}

	if len(modelLayers) > 0 {
		path, parent, metaDigest, err := resolveGGUFModelPath(modelLayers)
		if err != nil {
			return nil, err
		}
		m.ModelPath = path
		m.ParentModel = parent
		m.WeightBlobDigest = metaDigest
		if md, err := readGGUFMetadata(metaDigest); err == nil {
			m.metadata = md
		}
	}

	if m.ModelPath != "" {
		if f, err := loadGGUFMetadataAt(m.ModelPath); err == nil {
			applyGGUFGuessToModel(m, f)
		}
	}

	return m, nil
}

type ggufModelLayer struct {
	digest   string
	from     string
	blobPath string
}

// resolveGGUFModelPath picks the load path for one or more GGUF model layers.
//
// llama.cpp split GGUFs must be opened via the first shard (*-00001-of-NNNNN.gguf)
// with sibling shards discoverable under the same directory and naming prefix.
// Ollama stores shards as content-addressed blobs (sha256-…), so a multi-layer
// manifest cannot pass a bare blob path to the loader. When more than one model
// layer is present, materialize named symlinks under $OLLAMA_MODELS/splits/<id>/
// and return the first-shard path.
func resolveGGUFModelPath(layers []ggufModelLayer) (modelPath, parent, metaDigest string, err error) {
	if len(layers) == 1 {
		return layers[0].blobPath, layers[0].from, layers[0].digest, nil
	}

	type shard struct {
		ggufModelLayer
		base string
		idx  int // 1-based when parsed from filename
	}
	shards := make([]shard, 0, len(layers))
	for _, l := range layers {
		base := filepath.Base(strings.TrimSpace(l.from))
		if base == "" || base == "." {
			base = filepath.Base(l.blobPath)
		}
		idx, _, ok := parseGGUFSplitName(base)
		if !ok {
			idx = len(shards) + 1
		}
		shards = append(shards, shard{ggufModelLayer: l, base: base, idx: idx})
	}
	slices.SortFunc(shards, func(a, b shard) int {
		if a.idx != b.idx {
			return a.idx - b.idx
		}
		return strings.Compare(a.base, b.base)
	})
	// create-from stamps the same model name on every layer. Identical basenames
	// used to symlink every shard onto one path, so llama.cpp opened one file N times.
	bases := make([]string, len(shards))
	for i, s := range shards {
		bases[i] = s.base
	}
	if ggufSplitBasesCollapse(bases) {
		for i := range shards {
			shards[i].idx = i + 1
			shards[i].base = fmt.Sprintf("shard-%05d-of-%05d.gguf", i+1, len(shards))
		}
	}

	idSum := sha256.New()
	for _, s := range shards {
		_, _ = io.WriteString(idSum, s.digest)
		_, _ = io.WriteString(idSum, "\n")
	}
	splitID := fmt.Sprintf("%x", idSum.Sum(nil))[:16]
	dir := filepath.Join(envconfig.Models(), "splits", splitID)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", "", "", fmt.Errorf("gguf splits dir: %w", err)
	}

	for i, s := range shards {
		target := filepath.Join(dir, s.base)
		if err := replaceSymlink(s.blobPath, target); err != nil {
			return "", "", "", fmt.Errorf("gguf split link %s: %w", s.base, err)
		}
		shards[i].blobPath = target
	}
	first := shards[0]
	return first.blobPath, first.from, first.digest, nil
}

// ggufSplitBasesCollapse is true when the shard filenames are not unique
// llama.cpp split names. Each shard then gets a generated name so the links
// do not collapse onto one path.
func ggufSplitBasesCollapse(bases []string) bool {
	seen := map[string]struct{}{}
	for _, base := range bases {
		if _, ok := seen[base]; ok {
			return true
		}
		seen[base] = struct{}{}
		if _, _, ok := parseGGUFSplitName(base); !ok {
			return true
		}
	}
	return false
}

// parseGGUFSplitName parses llama.cpp split filenames: prefix-0000I-of-0000N.gguf.
// Returns the 1-based shard index, the total count, and ok.
func parseGGUFSplitName(base string) (idx, n int, ok bool) {
	const sep = "-of-"
	if !strings.HasSuffix(base, ".gguf") {
		return 0, 0, false
	}
	stem := strings.TrimSuffix(base, ".gguf")
	of := strings.LastIndex(stem, sep)
	if of < 0 {
		return 0, 0, false
	}
	right := stem[of+len(sep):]
	left := stem[:of]
	dash := strings.LastIndex(left, "-")
	if dash < 0 {
		return 0, 0, false
	}
	idxStr := left[dash+1:]
	i, err1 := strconv.Atoi(idxStr)
	total, err2 := strconv.Atoi(right)
	if err1 != nil || err2 != nil || i < 1 || total < 1 || i > total {
		return 0, 0, false
	}
	return i, total, true
}

// replaceSymlink creates path as a symlink to target, replacing any prior entry.
func replaceSymlink(oldname, path string) error {
	if abs, err := filepath.Abs(oldname); err == nil {
		oldname = abs
	}
	if cur, err := os.Readlink(path); err == nil && cur == oldname {
		return nil
	}
	_ = os.Remove(path)
	return os.Symlink(oldname, path)
}

// ensureBlob returns a local blob path, fetching from remote storage on miss when configured.
// Why: GetModel already walks every layer digest; transparent miss-fetch means
// run/chat keep working after storage push without a separate sync step.
func ensureBlob(digest string, expect int64) (string, error) {
	filename, err := manifest.BlobsPath(digest)
	if err != nil {
		return "", err
	}
	// An empty TEMPLATE or LICENSE is a real layer. Its digest is sha256 of
	// nothing, so a zero-byte file is the blob, and a missing one is rewritten.
	if remotestore.IsEmptyContentDigest(digest) {
		if fi, statErr := os.Stat(filename); statErr == nil && fi.Size() == 0 {
			return filename, nil
		}
		if err := os.WriteFile(filename, nil, 0o644); err != nil {
			return "", err
		}
		return filename, nil
	}
	if fi, err := os.Stat(filename); err == nil {
		if remotestore.BlobSizeMatches(fi.Size(), expect) {
			trusted, herr := remotestore.BlobContentTrusted(filename, digest, fi)
			if herr != nil {
				return "", herr
			}
			if trusted {
				return filename, nil
			}
		}
		// Wrong size, or the right size with the wrong bytes.
		_ = os.Remove(filename)
		remotestore.RemoveBlobStamp(filename)
	}
	if r := remotestore.Default(); r != nil && r.Enabled() {
		return r.Fetch(context.Background(), digest)
	}
	if _, err := os.Stat(filename); err != nil {
		return "", err
	}
	return filename, nil
}

func CopyModel(src, dst model.Name) error {
	if !dst.IsFullyQualified() {
		return model.Unqualified(dst)
	}
	if !src.IsFullyQualified() {
		return model.Unqualified(src)
	}

	if src.Filepath() == dst.Filepath() {
		return nil
	}

	manifests, err := manifest.Path()
	if err != nil {
		return err
	}

	dstpath := filepath.Join(manifests, dst.Filepath())
	if err := os.MkdirAll(filepath.Dir(dstpath), 0o755); err != nil {
		return err
	}

	srcpath := filepath.Join(manifests, src.Filepath())
	srcfile, err := os.Open(srcpath)
	if err != nil {
		return err
	}
	defer srcfile.Close()

	dstfile, err := os.Create(dstpath)
	if err != nil {
		return err
	}
	defer dstfile.Close()

	_, err = io.Copy(dstfile, srcfile)
	return err
}

func deleteUnusedLayers(deleteMap map[string]struct{}) error {
	// Ignore corrupt manifests to avoid blocking deletion of layers that are freshly orphaned
	manifests, err := manifest.Manifests(true)
	if err != nil {
		return err
	}

	for _, manifest := range manifests {
		for _, layer := range manifest.Layers {
			delete(deleteMap, layer.Digest)
		}

		delete(deleteMap, manifest.Config.Digest)
	}

	// only delete the files which are still in the deleteMap
	for k := range deleteMap {
		fp, err := manifest.BlobsPath(k)
		if err != nil {
			slog.Info(fmt.Sprintf("couldn't get file path for '%s': %v", k, err))
			continue
		}
		if err := os.Remove(fp); err != nil {
			slog.Info(fmt.Sprintf("couldn't remove file '%s': %v", fp, err))
			continue
		}
	}

	return nil
}

func PruneLayers() error {
	deleteMap := make(map[string]struct{})
	p, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}

	blobs, err := os.ReadDir(p)
	if err != nil {
		slog.Info(fmt.Sprintf("couldn't read dir '%s': %v", p, err))
		return err
	}

	for _, blob := range blobs {
		if blob.IsDir() {
			continue
		}

		info, err := blob.Info()
		if err != nil {
			slog.Error("couldn't stat blob", "blob", blob.Name(), "error", err)
			continue
		}
		if time.Since(info.ModTime()) < layerPruneGracePeriod {
			continue
		}

		name := blob.Name()
		name = strings.ReplaceAll(name, "-", ":")

		_, err = manifest.BlobsPath(name)
		if err != nil {
			if errors.Is(err, manifest.ErrInvalidDigestFormat) {
				// remove invalid blobs (e.g. partial downloads)
				if err := os.Remove(filepath.Join(p, blob.Name())); err != nil {
					slog.Error("couldn't remove blob", "blob", blob.Name(), "error", err)
				}
			}

			continue
		}

		deleteMap[name] = struct{}{}
	}

	slog.Info(fmt.Sprintf("total blobs: %d", len(deleteMap)))

	if err := deleteUnusedLayers(deleteMap); err != nil {
		slog.Error(fmt.Sprintf("couldn't remove unused layers: %v", err))
		return nil
	}

	slog.Info(fmt.Sprintf("total unused blobs removed: %d", len(deleteMap)))

	return nil
}

func PushModel(ctx context.Context, name string, regOpts *registryOptions, fn func(api.ProgressResponse)) error {
	n := model.ParseName(name)
	fn(api.ProgressResponse{Status: "retrieving manifest"})

	if n.ProtocolScheme == "http" && !regOpts.Insecure {
		return errInsecureProtocol
	}

	mf, err := manifest.ParseNamedManifest(n)
	if err != nil {
		fn(api.ProgressResponse{Status: "couldn't retrieve manifest"})
		return err
	}

	var layers []manifest.Layer
	layers = append(layers, mf.Layers...)
	if mf.Config.Digest != "" {
		layers = append(layers, mf.Config)
	}

	// Use fast transfer for models with tensor layers (many small blobs)
	if hasTensorLayers(layers) {
		// Read raw manifest JSON to preserve tensor metadata fields
		manifestPath, err := manifest.PathForName(n)
		if err != nil {
			return err
		}
		manifestJSON, err := os.ReadFile(manifestPath)
		if err != nil {
			return err
		}
		if err := pushWithTransfer(ctx, n, layers, manifestJSON, regOpts, fn); err != nil {
			return err
		}
		fn(api.ProgressResponse{Status: "success"})
		return nil
	}

	for _, layer := range layers {
		if err := uploadBlob(ctx, n, layer, regOpts, fn); err != nil {
			slog.Info(fmt.Sprintf("error uploading blob: %v", err))
			return err
		}
	}

	fn(api.ProgressResponse{Status: "pushing manifest"})
	requestURL := n.BaseURL()
	requestURL = requestURL.JoinPath("v2", n.DisplayNamespaceModel(), "manifests", n.Tag)

	manifestJSON, err := json.Marshal(mf)
	if err != nil {
		return err
	}

	headers := make(http.Header)
	headers.Set("Content-Type", "application/vnd.docker.distribution.manifest.v2+json")
	resp, err := makeRequestWithRetry(ctx, http.MethodPut, requestURL, headers, bytes.NewReader(manifestJSON), regOpts)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	fn(api.ProgressResponse{Status: "success"})

	return nil
}

func PullModel(ctx context.Context, name string, regOpts *registryOptions, fn func(api.ProgressResponse)) error {
	n := model.ParseName(name)
	key := n.DisplayShortest()
	if key == "" {
		key = name
	}
	_, err, _ := pullModelGroup.Do(key, func() (any, error) {
		return nil, pullModelOnce(ctx, name, regOpts, fn)
	})
	return err
}

func buildPullDeleteMap(n model.Name) map[string]struct{} {
	deleteMap := make(map[string]struct{})
	existingMf, err := manifest.ParseNamedManifest(n)
	if errors.Is(err, os.ErrNotExist) {
		return deleteMap
	}
	if err != nil {
		slog.Warn("pulling model with bad existing manifest", "name", n.DisplayShortest(), "error", err)
		return deleteMap
	}
	for _, l := range existingMf.Layers {
		deleteMap[l.Digest] = struct{}{}
	}
	if existingMf.Config.Digest != "" {
		deleteMap[existingMf.Config.Digest] = struct{}{}
	}
	return deleteMap
}

func pullModelOnce(ctx context.Context, name string, regOpts *registryOptions, fn func(api.ProgressResponse)) error {
	if regOpts == nil {
		regOpts = &registryOptions{}
	}

	if IsPirateFacePull(name) || IsPirateFacePull(strings.TrimSpace(regOpts.HFSource)) {
		local := model.ParseName(name)
		if IsPirateFacePull(name) {
			if ref, err := ParsePirateFaceSource(name); err == nil {
				local = pfLocalName(ref)
			}
		}
		deleteMap := buildPullDeleteMap(local)
		imported, err := tryPullPirateFace(ctx, name, local, regOpts, deleteMap, fn)
		if err != nil {
			return err
		}
		if imported {
			return nil
		}
	}

	if IsHFPull(name) || strings.TrimSpace(regOpts.HFSource) != "" {
		local := model.ParseName(name)
		if IsHFPull(name) {
			if ref, err := ParseHFSource(name); err == nil {
				local = hfLocalName(ref)
			}
		}
		deleteMap := buildPullDeleteMap(local)
		imported, err := tryPullHuggingFace(ctx, name, local, regOpts, deleteMap, fn)
		if err != nil {
			return err
		}
		if imported {
			return nil
		}
	}

	n := model.ParseName(name)

	// build deleteMap to prune unused layers
	deleteMap := buildPullDeleteMap(n)

	if n.ProtocolScheme == "http" && !regOpts.Insecure {
		return errInsecureProtocol
	}

	imported, err := tryImportFromLMStudio(ctx, n, deleteMap, fn)
	if err != nil {
		return err
	}
	if imported {
		return nil
	}

	fn(api.ProgressResponse{Status: "pulling manifest"})

	mf, manifestData, err := pullModelManifest(ctx, n, regOpts)
	if err != nil {
		return fmt.Errorf("pull model manifest: %s", err)
	}
	if hasTensorLayers(mf.Layers) {
		if err := mlx.CheckInit(); err != nil {
			slog.Debug("MLX is unavailable for safetensors model pull", "error", err)
			return errors.New("this model requires MLX support, but the MLX runtime is not available")
		}
	}

	var layers []manifest.Layer
	layers = append(layers, mf.Layers...)
	if mf.Config.Digest != "" {
		layers = append(layers, mf.Config)
	}

	// Use fast transfer for models with tensor layers (many small blobs)
	if hasTensorLayers(layers) {
		if err := pullWithTransfer(ctx, n, layers, manifestData, regOpts, fn); err != nil {
			return err
		}
		EnrichManifestAfterPull(n, fn)
		AutoExtractFlashMoESidecarAfterPull(n, fn)
		fn(api.ProgressResponse{Status: "success"})
		return nil
	}

	skipVerify := make(map[string]bool)
	for _, layer := range layers {
		cacheHit, err := downloadBlob(ctx, downloadOpts{
			n:       n,
			digest:  layer.Digest,
			regOpts: regOpts,
			fn:      fn,
		})
		if err != nil {
			return err
		}
		// If any download of a given digest was not a cache hit,
		// always verify it. Without this guard, a config entry
		// sharing a digest with a layer can overwrite the layer's
		// false (needs verification) with true (cache hit), since
		// the blob now exists on disk from the first download.
		if existing, ok := skipVerify[layer.Digest]; !ok {
			skipVerify[layer.Digest] = cacheHit
		} else {
			skipVerify[layer.Digest] = existing && cacheHit
		}
		delete(deleteMap, layer.Digest)
	}

	fn(api.ProgressResponse{Status: "verifying sha256 digest"})
	for _, layer := range layers {
		if skipVerify[layer.Digest] {
			continue
		}
		if err := verifyBlob(layer.Digest); err != nil {
			if errors.Is(err, errDigestMismatch) {
				fp, err := manifest.BlobsPath(layer.Digest)
				if err != nil {
					return err
				}
				if err := os.Remove(fp); err != nil {
					slog.Info(fmt.Sprintf("couldn't remove file with digest mismatch '%s': %v", fp, err))
				}
			}
			return err
		}
	}

	for _, layer := range layers {
		delete(deleteMap, layer.Digest)
	}
	delete(deleteMap, mf.Config.Digest)

	fn(api.ProgressResponse{Status: "writing manifest"})

	fp, err := manifest.PathForName(n)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
		return err
	}

	err = os.WriteFile(fp, manifestData, 0o644)
	if err != nil {
		slog.Info(fmt.Sprintf("couldn't write to %s", fp))
		return err
	}

	slog.Debug("manifest written", "path", fp, "sha256", fmt.Sprintf("%x", sha256.Sum256(manifestData)), "size", len(manifestData))

	if !envconfig.NoPrune() && len(deleteMap) > 0 {
		fn(api.ProgressResponse{Status: "removing unused layers"})
		if err := deleteUnusedLayers(deleteMap); err != nil {
			fn(api.ProgressResponse{Status: fmt.Sprintf("couldn't remove unused layers: %v", err)})
		}
	}

	EnrichManifestAfterPull(n, fn)
	AutoExtractFlashMoESidecarAfterPull(n, fn)
	fn(api.ProgressResponse{Status: "success"})

	return nil
}

// hasTensorLayers checks if any layer has tensor media type.
func hasTensorLayers(layers []manifest.Layer) bool {
	for _, layer := range layers {
		if layer.MediaType == manifest.MediaTypeImageTensor {
			return true
		}
	}
	return false
}

// pullWithTransfer uses the simplified x/transfer package for downloading blobs.
func pullWithTransfer(ctx context.Context, n model.Name, layers []manifest.Layer, manifestData []byte, regOpts *registryOptions, fn func(api.ProgressResponse)) error {
	blobs := make([]transfer.Blob, len(layers))
	for i, layer := range layers {
		blobs[i] = transfer.Blob{
			Digest: layer.Digest,
			Size:   layer.Size,
		}
	}

	destDir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}

	base := n.BaseURL()
	if base.Scheme != "http" && regOpts != nil && regOpts.Insecure {
		base.Scheme = "http"
	}
	baseURL := base.String()

	var totalSize int64
	for _, blob := range blobs {
		totalSize += blob.Size
	}

	progress := func(completed, total int64) {
		fn(api.ProgressResponse{
			Status:    "pulling model",
			Digest:    "sha256:model",
			Total:     total,
			Completed: completed,
		})
	}

	getToken := func(ctx context.Context, challenge transfer.AuthChallenge) (string, error) {
		return getAuthorizationToken(ctx, registryChallenge{
			Realm:   challenge.Realm,
			Service: challenge.Service,
			Scope:   challenge.Scope,
		}, base.Host)
	}

	if err := transfer.Download(ctx, transfer.DownloadOptions{
		Blobs:      blobs,
		BaseURL:    baseURL,
		DestDir:    destDir,
		Repository: n.DisplayNamespaceModel(),
		Progress:   progress,
		Token:      regOpts.Token,
		GetToken:   getToken,
		Logger:     slog.Default(),
		UserAgent:  GalleryUserAgent(),
	}); err != nil {
		return err
	}

	// Write manifest
	fn(api.ProgressResponse{Status: "writing manifest"})

	fp, err := manifest.PathForName(n)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(fp), 0o755); err != nil {
		return err
	}

	if err := os.WriteFile(fp, manifestData, 0o644); err != nil {
		return err
	}

	slog.Debug("manifest written", "path", fp, "sha256", fmt.Sprintf("%x", sha256.Sum256(manifestData)), "size", len(manifestData))
	return nil
}

// pushWithTransfer uses the simplified x/transfer package for uploading blobs and manifest.
func pushWithTransfer(ctx context.Context, n model.Name, layers []manifest.Layer, manifestJSON []byte, regOpts *registryOptions, fn func(api.ProgressResponse)) error {
	blobs := make([]transfer.Blob, len(layers))
	for i, layer := range layers {
		blobs[i] = transfer.Blob{
			Digest: layer.Digest,
			Size:   layer.Size,
			From:   layer.From,
		}
	}

	srcDir, err := manifest.BlobsPath("")
	if err != nil {
		return err
	}

	base := n.BaseURL()
	if base.Scheme != "http" && regOpts != nil && regOpts.Insecure {
		base.Scheme = "http"
	}
	baseURL := base.String()

	var totalSize int64
	for _, blob := range blobs {
		totalSize += blob.Size
	}

	progress := func(completed, total int64) {
		fn(api.ProgressResponse{
			Status:    "pushing model",
			Digest:    "sha256:model",
			Total:     total,
			Completed: completed,
		})
	}

	getToken := func(ctx context.Context, challenge transfer.AuthChallenge) (string, error) {
		return getAuthorizationToken(ctx, registryChallenge{
			Realm:   challenge.Realm,
			Service: challenge.Service,
			Scope:   challenge.Scope,
		}, base.Host)
	}

	return transfer.Upload(ctx, transfer.UploadOptions{
		Blobs:       blobs,
		BaseURL:     baseURL,
		SrcDir:      srcDir,
		Progress:    progress,
		Token:       regOpts.Token,
		GetToken:    getToken,
		Logger:      slog.Default(),
		Manifest:    manifestJSON,
		ManifestRef: n.Tag,
		Repository:  n.DisplayNamespaceModel(),
	})
}

func pullModelManifest(ctx context.Context, n model.Name, regOpts *registryOptions) (*manifest.Manifest, []byte, error) {
	requestURL := n.BaseURL().JoinPath("v2", n.DisplayNamespaceModel(), "manifests", n.Tag)

	headers := make(http.Header)
	headers.Set("Accept", "application/vnd.docker.distribution.manifest.v2+json")
	resp, err := makeRequestWithRetry(ctx, http.MethodGet, requestURL, headers, nil, regOpts)
	if err != nil {
		return nil, nil, err
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, nil, err
	}

	var m manifest.Manifest
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, nil, err
	}

	return &m, data, err
}

// GetSHA256Digest returns the SHA256 hash of a given buffer and returns it, and the size of buffer
func GetSHA256Digest(r io.Reader) (string, int64) {
	h := sha256.New()
	n, err := io.Copy(h, r)
	if err != nil {
		log.Fatal(err)
	}

	return fmt.Sprintf("sha256:%x", h.Sum(nil)), n
}

var errUnauthorized = errors.New("unauthorized: access denied")

func makeRequestWithRetry(ctx context.Context, method string, requestURL *url.URL, headers http.Header, body io.ReadSeeker, regOpts *registryOptions) (*http.Response, error) {
	for range 2 {
		resp, err := makeRequest(ctx, method, requestURL, headers, body, regOpts)
		if err != nil {
			if !errors.Is(err, context.Canceled) {
				slog.Info(fmt.Sprintf("request failed: %v", err))
			}

			return nil, err
		}

		switch {
		case resp.StatusCode == http.StatusUnauthorized:
			resp.Body.Close()

			// Handle authentication error with one retry
			challenge := parseRegistryChallenge(resp.Header.Get("www-authenticate"))
			token, err := getAuthorizationToken(ctx, challenge, requestURL.Host)
			if err != nil {
				return nil, err
			}
			regOpts.Token = token
			if body != nil {
				_, err = body.Seek(0, io.SeekStart)
				if err != nil {
					return nil, err
				}
			}
		case resp.StatusCode == http.StatusNotFound:
			resp.Body.Close()
			return nil, os.ErrNotExist
		case resp.StatusCode >= http.StatusBadRequest:
			defer resp.Body.Close()
			responseBody, err := io.ReadAll(resp.Body)
			if err != nil {
				return nil, fmt.Errorf("%d: %s", resp.StatusCode, err)
			}
			return nil, fmt.Errorf("%d: %s", resp.StatusCode, responseBody)
		default:
			return resp, nil
		}
	}

	return nil, errUnauthorized
}

// testMakeRequestDialContext specifies the dial function for the http client in
// makeRequest. It can be used to resolve hosts in model names to local
// addresses for testing. For example, the model name ("example.com/my/model")
// can be directed to push/pull from "127.0.0.1:1234".
//
// This is not safe to set across goroutines. It should be set in
// the main test goroutine, and not by tests marked to run in parallel with
// t.Parallel().
//
// It should be cleared after use, otherwise it will affect other tests.
//
// Ideally we would have some set this up the stack, but the code is not
// structured in a way that makes this easy, so this will have to do for now.
var testMakeRequestDialContext func(ctx context.Context, network, addr string) (net.Conn, error)

var errBlockedRedirect = errors.New("blocked redirect to a different host")

// isAllowedHost reports whether host may receive cross-host redirects.
var allowedRedirectHosts = []string{"ollama.com", "ollama.ai", "hf.co", "huggingface.co"}

func isAllowedHost(host string) bool {
	for _, h := range allowedRedirectHosts {
		if host == h || strings.HasSuffix(host, "."+h) {
			return true
		}
	}
	return false
}

func makeRequest(ctx context.Context, method string, requestURL *url.URL, headers http.Header, body io.Reader, regOpts *registryOptions) (*http.Response, error) {
	if requestURL.Scheme != "http" && regOpts != nil && regOpts.Insecure {
		requestURL.Scheme = "http"
	}

	req, err := http.NewRequestWithContext(ctx, method, requestURL.String(), body)
	if err != nil {
		return nil, err
	}

	if headers != nil {
		req.Header = headers
	}

	if regOpts != nil {
		if regOpts.Token != "" {
			req.Header.Set("Authorization", "Bearer "+regOpts.Token)
		} else if regOpts.Username != "" && regOpts.Password != "" {
			req.SetBasicAuth(regOpts.Username, regOpts.Password)
		}
	}

	ApplyGalleryUserAgent(req.Header)

	if s := req.Header.Get("Content-Length"); s != "" {
		contentLength, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return nil, err
		}

		req.ContentLength = contentLength
	}

	var checkRedirect func(req *http.Request, via []*http.Request) error
	if regOpts != nil {
		checkRedirect = regOpts.CheckRedirect
	}
	if checkRedirect == nil {
		insecure := regOpts != nil && regOpts.Insecure
		// Default redirect policy: same-host only, so a registry can't steer
		// manifest or blob requests at internal addresses. CDN-backed
		// registries redirect among their own hosts, allowed via
		// isAllowedHost. --insecure opts out for trusted LAN/local registries.
		checkRedirect = func(req *http.Request, via []*http.Request) error {
			if len(via) > 10 {
				return errMaxRedirectsExceeded
			}
			if insecure || req.URL.Host == via[0].URL.Host {
				return nil
			}
			if isAllowedHost(via[0].URL.Hostname()) && isAllowedHost(req.URL.Hostname()) {
				return nil
			}
			return errBlockedRedirect
		}
	}

	c := &http.Client{
		CheckRedirect: checkRedirect,
	}
	if testMakeRequestDialContext != nil {
		tr := http.DefaultTransport.(*http.Transport).Clone()
		tr.DialContext = testMakeRequestDialContext
		c.Transport = tr
	}
	return c.Do(req)
}

func getValue(header, key string) string {
	startIdx := strings.Index(header, key+"=")
	if startIdx == -1 {
		return ""
	}

	// Move the index to the starting quote after the key.
	startIdx += len(key) + 2
	endIdx := startIdx

	for endIdx < len(header) {
		if header[endIdx] == '"' {
			if endIdx+1 < len(header) && header[endIdx+1] != ',' { // If the next character isn't a comma, continue
				endIdx++
				continue
			}
			break
		}
		endIdx++
	}
	return header[startIdx:endIdx]
}

func parseRegistryChallenge(authStr string) registryChallenge {
	authStr = strings.TrimPrefix(authStr, "Bearer ")

	return registryChallenge{
		Realm:   getValue(authStr, "realm"),
		Service: getValue(authStr, "service"),
		Scope:   getValue(authStr, "scope"),
	}
}

var errDigestMismatch = errors.New("digest mismatch, file must be downloaded again")

func verifyBlob(digest string) error {
	fp, err := manifest.BlobsPath(digest)
	if err != nil {
		return err
	}

	f, err := os.Open(fp)
	if err != nil {
		return err
	}
	defer f.Close()

	fileDigest, _ := GetSHA256Digest(f)
	if digest != fileDigest {
		return fmt.Errorf("%w: want %s, got %s", errDigestMismatch, digest, fileDigest)
	}

	return nil
}
