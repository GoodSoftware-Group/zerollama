package model

// Keys for [ConfigV2.ModalityBackends] and [ConfigV2.BackendPaths].
const (
	ModalityImage      = "image"
	ModalitySpeech     = "speech"
	ModalityTranscribe = "transcribe"
	// ModalityVideoUnderstanding selects native ffmpeg sampling vs forwarding chat to SGLang when
	// operators already run a separate VLM stack—see docs/design/media/video-understanding.md.
	ModalityVideoUnderstanding = "video_understanding"
	// ModalityInference selects the local GPU inference driver (default: built-in ggml runner).
	ModalityInference = "inference"
	// ModalityDecisions selects the System-1 typed-decisions driver (Laya GGUF vs external CLM/Laya URL).
	// WHY a dedicated key: decisions is not chat; see docs/design/surfaces/laya-llama-cpp.md and docs/design/surfaces/clm.md.
	ModalityDecisions = "decisions"
	// ModalityExtract selects the entity-extract / NER driver (GLiNER C++ sibling).
	// WHY not decisions: span NER ≠ choice/score/noul; see docs/design/surfaces/gliner-cpp.md.
	ModalityExtract = "extract"
	// ModalityVideoGeneration selects the text-to-video driver (e.g. Wan via run_script).
	ModalityVideoGeneration = "video_generation"
)

// Backend driver names for [ConfigV2.ModalityBackends].
const (
	BackendMLXImagegen = "mlx-imagegen" // default MLX pipeline in Ollama
	BackendWhisper     = "whisper"      // whisper.cpp / compatible CLI
	// BackendQwen3ASR is a resident Qwen3-ASR process (qwen-asr). Whisper CLI is
	// the fallback when that process cannot start. See docs/design/media/multimodal-backends.md.
	BackendQwen3ASR = "qwen3-asr"
	// BackendLlamaASR is a Parakeet or Nemotron-transcribe GGUF served by llama-server
	// POST /v1/audio/transcriptions. The encoder (and Sortformer fusion, on
	// nemotron_transcribe) already lives in the vendored mtmd graph.
	BackendLlamaASR      = "llama-asr"
	BackendPiper         = "piper"          // Piper TTS (CPU ONNX)
	BackendKokoro        = "kokoro"         // Local Kokoro ONNX TTS (CPU). Distinct from remote-tts kokoro tags.
	BackendMusic3        = "music3"         // MiniMax Music 3 (mlx-audio / later music-cli). Not Piper. Not H3 AudioVAE.
	BackendRemoteTTS     = "remote-tts"     // OpenAI-compatible HTTP TTS (Chatterbox/Orpheus/Kokoro/…)
	BackendExternalImage = "external-image" // user-provided command (see docs)
	BackendOpenVINOImage = "openvino-image" // OpenVINO GenAI Text2ImagePipeline (see docs/design/media/sd-openvino-a380.md)
	BackendVideoNative   = "native"         // ffmpeg frame sampling inside Ollama (default when unset)
	BackendSGLang        = "sglang"         // forward OpenAI chat to SGLang HTTP API
	// BackendOpenAIRemote forwards OpenAI /v1/chat/completions to an external
	// OpenAI-compatible server (e.g. glm-flash-lite EXL3 sidecar). Config-only
	// tag — no GGUF load. See docs/research/glm-flash-lite-ladder.md GF3.
	BackendOpenAIRemote     = "openai-remote"
	BackendZerollamaRuntime = "zerollama-runtime" // Python GGUF runtime sidecar (see runtime/)
	// BackendCLM routes POST /v1/decisions|/v1/systemone through native Go heads
	// (ZEROLLAMA_CLM_HEADS + ZEROLLAMA_CLM_EMB_URL) or optional ZEROLLAMA_CLM_URL.
	// WHY not GGUF chat arch: CLM is dual-embed + MLP heads; see docs/design/surfaces/clm.md.
	BackendCLM = "clm"
	// BackendLaya marks an external Laya Decider via ZEROLLAMA_LAYA_URL (LAYA4 sidecar).
	// Local GGUF Laya uses architecture=laya and needs no modality backend.
	BackendLaya = "laya"
	// BackendOpenJev routes POST /v1/decisions|/v1/systemone to DiffusionGemma
	// llama-diffusion-gemma-server via ZEROLLAMA_OPENJEV_URL (DG2).
	// WHY not chat arch / not prod LLAMA_SERVER_BIN: block-diffusion sibling binary;
	// WHY name "openjev": Jev-shaped public wire; engine is DiffusionGemma (uncalibrated v0).
	// See docs/design/surfaces/diffusion-gemma-llama-cpp.md + docs/design/surfaces/diffusion-gemma-readout-design.md.
	BackendOpenJev = "openjev"
	// BackendGliner routes POST /v1/extract|/v1/gliner to gliner-server via
	// ZEROLLAMA_GLINER_URL (GL2). WHY not llama-server: ONNX GLiNER.cpp sibling.
	BackendGliner = "gliner"
	// BackendGlinerDecide routes POST /v1/decisions|/v1/systemone (and mechanical
	// /v1/gliner-decide) to the Fastino GLiNER2.5-Decide Python sibling via
	// ZEROLLAMA_GLINER_DECIDE_URL (GD*). WHY not BackendGliner: Decide is triage
	// (choice/score/noul), not span NER — see docs/design/surfaces/gliner-decide.md.
	BackendGlinerDecide = "gliner-decide"
	BackendWan          = "wan" // Wan2.x: Python generate.py, or video-cli when backend_paths.video_cli / ZEROLLAMA_VIDEO_CLI is set
	// BackendLTX is Wan2GP LTXV (13B distilled quanto or 2B distilled FP8) via scripts/video/ltx_video_generate.py.
	// See docs/design/media/ltx-t2v.md — not LTX-2/Gemma on ≤24 GiB hosts.
	BackendLTX = "ltx"
	// BackendH3 is Darwin video-c MiniMax-H3 (`--family h3 --generate`). Tiny T2VA
	// (5×32²) and 768-canvas T2VA (1 layer); not 50-layer host. See docs/design/media/video-c.md.
	BackendH3 = "h3"
	// BackendHunyuan is HunyuanVideo 1.5 (8.3B DiT): official generate.py on 16GB CUDA
	// (480p CFG-distilled) or PocketAI MLX bf16 on Darwin UMA. See docs/design/media/hunyuan-video.md.
	BackendHunyuan = "hunyuan"
	// BackendRIFE is reserved for classical optical-flow inbetweens (not shipped yet).
	// WHY reserve the name now: same /v1/videos + /v1/media contracts as Wan so agents
	// and OpenAPI do not learn a second upload protocol when classical inbetweens ship.
	// See docs/design/media/media-uploads.md + docs/design/media/wan-t2v.md.
	BackendRIFE = "rife"
	// BackendComfyUI orchestrates a running ComfyUI server for agent-max image utility
	// (edit/img2img/ControlNet/LoRA on Qwen/FLUX/GLM graphs). WHY not mlx-imagegen:
	// porting each HF DiT into x/imagegen costs months; Comfy already packs those
	// workflows. WHY not external-image: that hook has no named workflows or discovery.
	// See docs/design/media/comfyui-image-backend.md.
	BackendComfyUI = "comfyui"
)

// BackendPathNeuronCatalog is the ConfigV2.BackendPaths key for a per-model
// measured neuron catalog (backend_paths.neuron_catalog).
const BackendPathNeuronCatalog = "neuron_catalog"
