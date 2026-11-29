// HunyuanVideo 1.5 /v1/videos devices (CUDA 480p CFG-distilled + Darwin MLX bf16).
//
// Separate from Wan so a 16g tier does not inherit Wan's frame cap. Official generate.py
// is Linux/CUDA-only; PocketAI MLX is Darwin-only. Tags refuse the other OS with 400.
// See docs/design/media/hunyuan-video.md.
package server

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"time"

	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

const (
	hunyuanProfile15T2V    = "hunyuanvideo-1.5-t2v"
	hunyuanProfile15I2V    = "hunyuanvideo-1.5-i2v"
	hunyuanProfile15T2VMLX = "hunyuanvideo-1.5-t2v-mlx"

	hunyuan15CudaDefaultSize   = "832x480" // 480p landscape bucket (aspect 832:480)
	hunyuan15CudaDefaultFrames = 121
	hunyuan15CudaDefaultSteps  = 50
	hunyuan15CudaTimeoutSec    = 7200
	hunyuan15CudaMaxFrames     = 121
	hunyuan15CudaMinGPUGiB     = 14 // under ~14 GiB → 503
	hunyuan15CudaMinHostGiB    = 64 // DiT + Qwen2.5-VL staged on CPU under offload
	hunyuan15CudaMinFreeGiB    = 40
	hunyuan15CudaVRAMNeedMiB   = 14000 // fp16 Qwen encoder on GPU during prompt encode

	hunyuan15MLXDefaultSize   = "832x480"
	hunyuan15MLXDefaultFrames = 81 // 4n+1; ~3.4s @ 24fps (pack smoke is 9 frames)
	hunyuan15MLXDefaultSteps  = 10 // distilled pack step count
	hunyuan15MLXTimeoutSec    = 14400
	hunyuan15MLXMaxFrames     = 121
	hunyuan15MLXMinHostGiB    = 48 // bf16 pack ~31.6 GiB; 128GB and 64GB boxes pass
	hunyuan15MLXMinFreeGiB    = 36

	hunyuan15DistilledT2VDir = "transformer/480p_t2v_distilled"
	hunyuan15DistilledI2VDir = "transformer/480p_i2v_distilled"
	hunyuan15SiglipRel       = "vision_encoder/siglip"
)

func isHunyuan15T2VCudaProfile(profile string) bool {
	return strings.ToLower(strings.TrimSpace(profile)) == hunyuanProfile15T2V
}

func isHunyuan15I2VProfile(profile string) bool {
	return strings.ToLower(strings.TrimSpace(profile)) == hunyuanProfile15I2V
}

func isHunyuan15CudaProfile(profile string) bool {
	return isHunyuan15T2VCudaProfile(profile) || isHunyuan15I2VProfile(profile)
}

func isHunyuan15MLXProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == hunyuanProfile15T2VMLX || strings.HasSuffix(p, "hunyuanvideo-1.5-t2v-mlx")
}

func isHunyuan15Profile(profile string) bool {
	return isHunyuan15CudaProfile(profile) || isHunyuan15MLXProfile(profile)
}

func errHunyuan15CudaUnsupportedPlatform() error {
	if runtime.GOOS == "darwin" {
		return errors.New("hunyuanvideo-1.5-t2v/i2v require CUDA; use hunyuanvideo-1.5-t2v-mlx on Darwin UMA")
	}
	return nil
}

// Overridable in tests so Darwin CI can exercise CUDA payload assembly.
var hunyuan15CudaPlatformErr = errHunyuan15CudaUnsupportedPlatform

func errHunyuan15MLXUnsupportedPlatform() error {
	if runtime.GOOS != "darwin" {
		return errors.New("hunyuanvideo-1.5-t2v-mlx requires Darwin / Apple Silicon UMA; use hunyuanvideo-1.5-t2v or hunyuanvideo-1.5-i2v on NVIDIA")
	}
	return nil
}

// Overridable in tests so Linux CI can exercise MLX payload assembly.
var hunyuan15MLXPlatformErr = errHunyuan15MLXUnsupportedPlatform

func validateHunyuan15CudaPlan(cfg model.VideoGenerationConfig, opts map[string]any, keyframeLabels []string) error {
	if err := hunyuan15CudaPlatformErr(); err != nil {
		return err
	}
	if isHunyuan15I2VProfile(cfg.Profile) {
		hasRef := media.OptionString(opts, "reference_image") != ""
		if !hasRef && len(keyframeLabels) == 0 {
			return errors.New("hunyuanvideo-1.5-i2v requires options.reference_image or a single keyframe")
		}
		if hasRef && len(keyframeLabels) > 0 {
			return errors.New("hunyuanvideo-1.5-i2v: use either options.reference_image or keyframes, not both")
		}
		if !hasRef && len(keyframeLabels) != 1 {
			return errors.New("hunyuanvideo-1.5-i2v accepts a single keyframe still")
		}
	} else if len(keyframeLabels) > 0 {
		return errors.New("keyframes are not supported for hunyuanvideo-1.5-t2v")
	}
	if cfg.Frames > 0 {
		if cfg.Frames > hunyuan15CudaMaxFrames {
			return fmt.Errorf("options.frames max is %d for HunyuanVideo 1.5 CUDA (got %d)", hunyuan15CudaMaxFrames, cfg.Frames)
		}
		if cfg.Frames%4 != 1 {
			return fmt.Errorf("options.frames must be 4n+1 for HunyuanVideo 1.5 (got %d; default %d)", cfg.Frames, hunyuan15CudaDefaultFrames)
		}
	}
	if err := validateHunyuan15Size(cfg.Size); err != nil {
		return err
	}
	return nil
}

func validateHunyuan15MLXPlan(cfg model.VideoGenerationConfig, keyframeLabels []string) error {
	if err := hunyuan15MLXPlatformErr(); err != nil {
		return err
	}
	if len(keyframeLabels) > 0 {
		return errors.New("keyframes are not supported for hunyuanvideo-1.5-t2v-mlx (text-to-video)")
	}
	if cfg.Frames > 0 {
		if cfg.Frames > hunyuan15MLXMaxFrames {
			return fmt.Errorf("options.frames max is %d for HunyuanVideo 1.5 MLX (got %d)", hunyuan15MLXMaxFrames, cfg.Frames)
		}
		if cfg.Frames%4 != 1 {
			return fmt.Errorf("options.frames must be 4n+1 for HunyuanVideo 1.5 MLX (got %d; default %d)", cfg.Frames, hunyuan15MLXDefaultFrames)
		}
	}
	if err := validateHunyuan15Size(cfg.Size); err != nil {
		return err
	}
	return nil
}

// validateHunyuan15Size allows only the published 480p buckets. generate.py does not
// take WxH; it snaps --aspect_ratio through the 640-base crop list. Passing "16:9"
// lands on 848×480, not 832×480 — so we only admit the two buckets and pass W:H.
func validateHunyuan15Size(size string) error {
	s := strings.TrimSpace(size)
	if s == "" {
		return nil
	}
	w, h, ok := parseStrictWxH(s)
	if !ok {
		return fmt.Errorf("invalid size %q for HunyuanVideo 1.5 (want 832x480 or 480x832)", size)
	}
	if !hunyuan15AllowedCanvas(w, h) {
		return fmt.Errorf("HunyuanVideo 1.5 size must be 832x480 or 480x832 (got %dx%d); 720p and other canvases are not supported on these tags", w, h)
	}
	return nil
}

// applyHunyuan15Defaults fills unset frames, steps, and size. Called before the
// shared resolver chain so an "mlx" substring is not claimed by ltx-mlx.
func applyHunyuan15Defaults(cfg *model.VideoGenerationConfig) {
	if cfg == nil || !isHunyuan15Profile(cfg.Profile) {
		return
	}
	if cfg.Frames <= 0 {
		if isHunyuan15MLXProfile(cfg.Profile) {
			cfg.Frames = hunyuan15MLXDefaultFrames
		} else {
			cfg.Frames = hunyuan15CudaDefaultFrames
		}
	}
	if cfg.Steps <= 0 {
		if isHunyuan15MLXProfile(cfg.Profile) {
			cfg.Steps = hunyuan15MLXDefaultSteps
		} else {
			cfg.Steps = hunyuan15CudaDefaultSteps
		}
	}
	if strings.TrimSpace(cfg.Size) == "" {
		cfg.Size = hunyuan15CudaDefaultSize
	}
}

func hunyuan15AllowedCanvas(w, h int) bool {
	return (w == 832 && h == 480) || (w == 480 && h == 832)
}

// hunyuan15AspectRatio is generate.py --aspect_ratio as W:H so the 480p crop list
// snaps to the requested bucket (832:480 → 832×480; "16:9" would snap to 848×480).
func hunyuan15AspectRatio(w, h int) string {
	return fmt.Sprintf("%d:%d", w, h)
}

// hunyuan15GPUInventory returns visible GPU count and largest TotalMemory in bytes.
// Overridable for tests.
var hunyuan15GPUInventory = largestVisibleGPU

func admitHunyuan15GPU(cfg model.VideoGenerationConfig) error {
	gpus, largestBytes := hunyuan15GPUInventory()
	if gpus == 0 {
		return fmt.Errorf("hunyuanvideo-1.5 CUDA requires a GPU (≥%d GiB); none discovered", hunyuan15CudaMinGPUGiB)
	}
	need := uint64(hunyuan15CudaMinGPUGiB) * format.GibiByte
	if largestBytes < need {
		return fmt.Errorf("hunyuanvideo-1.5 CUDA needs ≥%d GiB VRAM (16GB-class card); largest visible is %s", hunyuan15CudaMinGPUGiB, format.HumanBytes2(largestBytes))
	}
	_ = cfg
	return nil
}

func admitHunyuan15CudaHostRAM(cfg model.VideoGenerationConfig) error {
	_ = cfg
	return admitHostRAMFloor(hostRAMFloor{
		warnName:    "hunyuan 1.5 CUDA host admission",
		minTotalGiB: hunyuan15CudaMinHostGiB,
		minFreeGiB:  hunyuan15CudaMinFreeGiB,
		overrideEnv: "ZEROLLAMA_HUNYUAN_MIN_HOST_RAM_GIB",
		forceEnv:    "ZEROLLAMA_HUNYUAN_MIN_HOST_RAM_FORCE",
		totalErr: func(need int, have string) error {
			return fmt.Errorf("host RAM too small for hunyuanvideo-1.5 CUDA: need ≥%d GiB total (have %s); DiT + Qwen2.5-VL stage on CPU under offload", need, have)
		},
		freeErr: func(need int, have string) error {
			return fmt.Errorf("insufficient free host RAM for hunyuanvideo-1.5 CUDA: need ≥%d GiB MemAvailable (have %s)", need, have)
		},
	})
}

func admitHunyuan15MLXHostRAM(cfg model.VideoGenerationConfig) error {
	_ = cfg
	return admitHostRAMFloor(hostRAMFloor{
		warnName:    "hunyuan 1.5-mlx host admission",
		minTotalGiB: hunyuan15MLXMinHostGiB,
		minFreeGiB:  hunyuan15MLXMinFreeGiB,
		overrideEnv: "ZEROLLAMA_HUNYUAN_MIN_HOST_RAM_GIB",
		forceEnv:    "ZEROLLAMA_HUNYUAN_MIN_HOST_RAM_FORCE",
		totalErr: func(need int, have string) error {
			return fmt.Errorf("unified memory too small for hunyuanvideo-1.5-t2v-mlx: need ≥%d GiB (have %s); bf16 pack is ~31.6 GiB", need, have)
		},
		freeErr: func(need int, have string) error {
			return fmt.Errorf("insufficient free unified memory for hunyuanvideo-1.5-t2v-mlx: need ≥%d GiB available (have %s)", need, have)
		},
	})
}

func admitHunyuan15(cfg model.VideoGenerationConfig) error {
	if isHunyuan15MLXProfile(cfg.Profile) {
		return admitHunyuan15MLXHostRAM(cfg)
	}
	if err := admitHunyuan15GPU(cfg); err != nil {
		return err
	}
	return admitHunyuan15CudaHostRAM(cfg)
}

func hunyuan15SiglipDir(ckpt string) string {
	return filepath.Join(ckpt, filepath.FromSlash(hunyuan15SiglipRel))
}

func hunyuan15SiglipPresent(ckpt string) bool {
	st, err := os.Stat(hunyuan15SiglipDir(ckpt))
	return err == nil && st.IsDir()
}

func buildHunyuan15CudaPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if err := hunyuan15CudaPlatformErr(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repo, "scripts", "video", "hunyuan_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("hunyuan wrapper script not found at %s", scriptPath)
	}

	hvRepo := expandUserPath(modality.PathFor(cfg, "hunyuan15_repo"))
	if hvRepo == "" {
		hvRepo = expandUserPath("~/.zerollama/third_party/hunyuan/HunyuanVideo-1.5")
	}
	ckpt := expandUserPath(modality.PathFor(cfg, "hunyuan15_ckpt"))
	if ckpt == "" {
		ckpt = filepath.Join(hvRepo, "ckpts")
	}
	venv := expandUserPath(modality.PathFor(cfg, "hunyuan15_venv"))
	if venv == "" {
		venv = expandUserPath("~/.zerollama/third_party/hunyuan/venv-hunyuan15")
	}

	variant := "t2v"
	transformerRel := hunyuan15DistilledT2VDir
	if isHunyuan15I2VProfile(vcfg.Profile) {
		variant = "i2v"
		transformerRel = hunyuan15DistilledI2VDir
	}
	transformerDir := filepath.Join(ckpt, filepath.FromSlash(transformerRel))
	if st, err := os.Stat(transformerDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("HunyuanVideo 1.5 distilled transformer missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5", transformerDir)
	}
	if isHunyuan15I2VProfile(vcfg.Profile) && !hunyuan15SiglipPresent(ckpt) {
		return wanVideoJobPayload{}, fmt.Errorf("hunyuanvideo-1.5-i2v requires gated FLUX.1-Redux SigLIP at %s — accept the Black Forest Labs license and download black-forest-labs/FLUX.1-Redux-dev into that path (T2V runs without it)", hunyuan15SiglipDir(ckpt))
	}
	pythonBin := filepath.Join(venv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("HunyuanVideo 1.5 venv python missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5", pythonBin)
	}
	generatePy := filepath.Join(hvRepo, "generate.py")
	if _, err := os.Stat(generatePy); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("HunyuanVideo 1.5 generate.py missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5", generatePy)
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = hunyuan15CudaDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = hunyuan15CudaDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = hunyuan15CudaDefaultSteps
	}
	timeout := vcfg.TimeoutSec
	if timeout <= 0 {
		timeout = hunyuan15CudaTimeoutSec
	}
	outputPath := videoArtifactPath("{job_id}")
	w, h, ok := parseStrictWxH(size)
	if !ok || !hunyuan15AllowedCanvas(w, h) {
		w, h = 832, 480
	}
	aspect := hunyuan15AspectRatio(w, h)

	env := map[string]string{
		"HUNYUAN_PROFILE":                  vcfg.Profile,
		"HUNYUAN_VARIANT":                  variant,
		"HUNYUAN_PROMPT":                   prompt,
		"HUNYUAN_SIZE":                     fmt.Sprintf("%dx%d", w, h),
		"HUNYUAN_WIDTH":                    strconv.Itoa(w),
		"HUNYUAN_HEIGHT":                   strconv.Itoa(h),
		"HUNYUAN_ASPECT_RATIO":             aspect,
		"HUNYUAN_FRAMES":                   strconv.Itoa(frames),
		"HUNYUAN_STEPS":                    strconv.Itoa(steps),
		"HUNYUAN_RESOLUTION":               "480p",
		"HUNYUAN_CFG_DISTILLED":            "true",
		"HUNYUAN_OFFLOADING":               "true",
		"HUNYUAN_GROUP_OFFLOADING":         "true",
		"HUNYUAN_OVERLAP_GROUP_OFFLOADING": "false",
		"HUNYUAN_SR":                       "false",
		"HUNYUAN_REWRITE":                  "false",
		"HUNYUAN_SAVE_GENERATION_CONFIG":   "false",
		"HUNYUAN_USE_SAGEATTN":             "false",
		"HUNYUAN_SPARSE_ATTN":              "false",
		"HUNYUAN_DTYPE":                    "bf16",
		"HUNYUAN_OUTPUT_PATH":              outputPath,
		"HUNYUAN_VENV":                     venv,
		"HUNYUAN_PYTHON":                   pythonBin,
		"HUNYUAN_REPO":                     hvRepo,
		"HUNYUAN_CKPT_DIR":                 ckpt,
		"HUNYUAN_TRANSFORMER_DIR":          transformerRel,
		"HUNYUAN_GENERATE_PY":              generatePy,
		"HUNYUAN_SUBPROCESS_TIMEOUT":       strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":                outputPath,
		"VIDEO_FRAMES":                     strconv.Itoa(frames),
		"VIDEO_SIZE":                       fmt.Sprintf("%dx%d", w, h),
		"VIDEO_VRAM_NEED_MIB":              strconv.Itoa(hunyuan15CudaVRAMNeedMiB),
	}
	if seed != nil {
		env["HUNYUAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if keyframeDir != "" {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["HUNYUAN_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["HUNYUAN_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
	}
	if isHunyuan15I2VProfile(vcfg.Profile) && env["HUNYUAN_IMAGE"] == "" {
		return wanVideoJobPayload{}, errors.New("hunyuanvideo-1.5-i2v requires a staged input image")
	}

	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   fmt.Sprintf("%dx%d", w, h),
	}, nil
}

func buildHunyuan15MLXPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if err := hunyuan15MLXPlatformErr(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repo, "scripts", "video", "hunyuan_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("hunyuan wrapper script not found at %s", scriptPath)
	}

	modelDir := expandUserPath(modality.PathFor(cfg, "hunyuan15_mlx_dir"))
	if modelDir == "" {
		modelDir = expandUserPath("~/.zerollama/third_party/hunyuan/HunyuanVideo-1.5-MLX")
	}
	venv := expandUserPath(modality.PathFor(cfg, "hunyuan15_mlx_venv"))
	if venv == "" {
		venv = expandUserPath("~/.zerollama/third_party/hunyuan/venv-hunyuan15-mlx")
	}
	if st, err := os.Stat(modelDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("HunyuanVideo 1.5 MLX dir missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5-mlx", modelDir)
	}
	pythonBin := filepath.Join(venv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("HunyuanVideo 1.5 MLX venv python missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5-mlx", pythonBin)
	}
	cli := filepath.Join(venv, "bin", "pocketai-video")
	if _, err := os.Stat(cli); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("pocketai-video missing at %s — run ./scripts/video/install_hunyuan_video.sh --profile 1.5-mlx", cli)
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = hunyuan15MLXDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = hunyuan15MLXDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = hunyuan15MLXDefaultSteps
	}
	timeout := vcfg.TimeoutSec
	if timeout <= 0 {
		timeout = hunyuan15MLXTimeoutSec
	}
	outputPath := videoArtifactPath("{job_id}")
	w, h, ok := parseStrictWxH(size)
	if !ok || !hunyuan15AllowedCanvas(w, h) {
		w, h = 832, 480
	}

	env := map[string]string{
		"HUNYUAN_PROFILE":            vcfg.Profile,
		"HUNYUAN_VARIANT":            "t2v-mlx",
		"HUNYUAN_PROMPT":             prompt,
		"HUNYUAN_SIZE":               fmt.Sprintf("%dx%d", w, h),
		"HUNYUAN_WIDTH":              strconv.Itoa(w),
		"HUNYUAN_HEIGHT":             strconv.Itoa(h),
		"HUNYUAN_FRAMES":             strconv.Itoa(frames),
		"HUNYUAN_STEPS":              strconv.Itoa(steps),
		"HUNYUAN_OUTPUT_PATH":        outputPath,
		"HUNYUAN_VENV":               venv,
		"HUNYUAN_PYTHON":             pythonBin,
		"HUNYUAN_MLX_DIR":            modelDir,
		"HUNYUAN_MLX_CLI":            cli,
		"HUNYUAN_MLX_REVISION":       "v1.1.0-bf16",
		"HUNYUAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":          outputPath,
		"VIDEO_FRAMES":               strconv.Itoa(frames),
		"VIDEO_SIZE":                 fmt.Sprintf("%dx%d", w, h),
	}
	if seed != nil {
		env["HUNYUAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}

	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   fmt.Sprintf("%dx%d", w, h),
	}, nil
}

func buildHunyuanVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if isHunyuan15MLXProfile(vcfg.Profile) {
		return buildHunyuan15MLXPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
	}
	return buildHunyuan15CudaPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
}
