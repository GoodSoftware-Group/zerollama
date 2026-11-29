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

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

// Wan 2.2 A14B devices (CUDA Q4 + Darwin MLX). Kept out of video_generate.go so
// the shared Wan/LTX/H3 path does not grow another recipe.

const (
	wanProfile22T2VA14B      = "wan2.2-t2v-a14b"
	wanProfile22I2VA14B      = "wan2.2-i2v-a14b"
	wanProfile22T2VA14BMLX   = "wan2.2-t2v-a14b-mlx"
	wanA14BDefaultSize       = "480x832" // DiffSynth Q4 canvas (width×height)
	wanA14BMLXDefaultSize    = "832x480" // PocketAI / mlx bf16 measured canvas
	wanA14BDefaultFrames     = 81
	wanA14BDefaultSteps      = 40
	wanA14BMinHostGiB        = 40 // both Q4 experts staged on CPU
	wanA14BMinFreeHostGiB    = 28
	wanA14BMinGPUGiB         = 14        // under ~14 GiB → 503
	wanA14BMLXMinHostGiB     = 96        // 128GB UMA passes; 64GB Mac → 503
	wanA14BMLXMinFreeHostGiB = 48        // bf16 peak ~41 GiB at 512×320; 832×480 needs headroom
	wanA14BMaxArea           = 480 * 832 // refuse 720p on 16GB Q4 / MLX defaults
	wanA14BTimeoutSec        = 7200
	wanA14BMLXTimeoutSec     = 14400
)

// isWanA14BT2VCudaProfile is Wan2.2 T2V A14B Q4 GGUF via DiffSynth-Engine (16GB NVIDIA).
func isWanA14BT2VCudaProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22T2VA14B
}

// isWanA14BI2VProfile is Wan2.2 I2V A14B Q4 GGUF via DiffSynth-Engine (16GB NVIDIA).
func isWanA14BI2VProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22I2VA14B
}

// isWanA14BCudaProfile covers both CUDA Q4 A14B tags.
func isWanA14BCudaProfile(profile string) bool {
	return isWanA14BT2VCudaProfile(profile) || isWanA14BI2VProfile(profile)
}

// isWanA14BMLXProfile is Wan2.2 T2V A14B MLX bf16 on 128GB Apple UMA.
func isWanA14BMLXProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22T2VA14BMLX || p == "t2v-a14b-mlx" || p == "a14b-mlx"
}

// isWanA14BProfile covers CUDA Q4 and Darwin MLX A14B tags.
func isWanA14BProfile(profile string) bool {
	return isWanA14BCudaProfile(profile) || isWanA14BMLXProfile(profile)
}

func errWanA14BCudaUnsupportedPlatform() error {
	if runtime.GOOS == "darwin" {
		return errors.New("wan2.2-*-a14b Q4 requires CUDA; use wan2.2-t2v-a14b-mlx on Darwin UMA")
	}
	return nil
}

// Overridable in tests so Darwin CI can exercise Q4 payload path assembly.
var wanA14BCudaPlatformErr = errWanA14BCudaUnsupportedPlatform

func errWanA14BMLXUnsupportedPlatform() error {
	if runtime.GOOS != "darwin" {
		return errors.New("wan2.2-t2v-a14b-mlx requires Darwin / Apple Silicon UMA; use wan2.2-t2v-a14b or wan2.2-i2v-a14b on NVIDIA")
	}
	return nil
}

// Overridable in tests so Linux CI can exercise MLX payload path assembly.
var wanA14BMLXPlatformErr = errWanA14BMLXUnsupportedPlatform

func validateWanA14BCudaPlan(cfg model.VideoGenerationConfig, opts map[string]any, keyframeLabels []string) error {
	if err := wanA14BCudaPlatformErr(); err != nil {
		return err
	}
	if isWanA14BI2VProfile(cfg.Profile) {
		hasRef := media.OptionString(opts, "reference_image") != ""
		if !hasRef && len(keyframeLabels) == 0 {
			return errors.New("wan2.2-i2v-a14b requires options.reference_image or a single keyframe")
		}
		if hasRef && len(keyframeLabels) > 0 {
			return errors.New("wan2.2-i2v-a14b: use either options.reference_image or keyframes, not both")
		}
		if !hasRef && len(keyframeLabels) != 1 {
			return errors.New("wan2.2-i2v-a14b accepts a single keyframe still")
		}
	} else if len(keyframeLabels) > 0 {
		return errors.New("keyframes are not supported for wan2.2-t2v-a14b")
	}
	if cfg.Frames > 0 && cfg.Frames%4 != 1 {
		return fmt.Errorf("options.frames must be 4n+1 for A14B (got %d; default 81)", cfg.Frames)
	}
	if err := validateWanA14BSize(cfg.Size); err != nil {
		return err
	}
	return nil
}

func validateWanA14BMLXPlan(cfg model.VideoGenerationConfig, keyframeLabels []string) error {
	if err := wanA14BMLXPlatformErr(); err != nil {
		return err
	}
	if len(keyframeLabels) > 0 {
		return errors.New("keyframes are not supported for wan2.2-t2v-a14b-mlx (text-to-video)")
	}
	if cfg.Frames > 0 && cfg.Frames%4 != 1 {
		return fmt.Errorf("options.frames must be 4n+1 for A14B MLX (got %d; default 81)", cfg.Frames)
	}
	if err := validateWanA14BSize(cfg.Size); err != nil {
		return err
	}
	return nil
}

// validateWanA14BSize refuses 720p and other canvases above the published 480×832 / 832×480 area.
// Empty size uses the profile default (applied later). Width/height must be multiples of 16 (Wan2.1 VAE).
func validateWanA14BSize(size string) error {
	s := strings.TrimSpace(size)
	if s == "" {
		return nil
	}
	w, h, ok := parseStrictWxH(s)
	if !ok {
		return fmt.Errorf("invalid size %q for A14B (want WIDTHxHEIGHT, e.g. 480x832)", size)
	}
	if w%16 != 0 || h%16 != 0 {
		return fmt.Errorf("A14B size must be multiples of 16 (got %dx%d)", w, h)
	}
	if w*h > wanA14BMaxArea {
		return fmt.Errorf("A14B canvas max area is %d (480x832 / 832x480); got %dx%d — 720p is not supported on these tags", wanA14BMaxArea, w, h)
	}
	return nil
}

// buildWanA14BCudaPayload builds run_script env for DiffSynth-Engine Q4 A14B (16GB NVIDIA).
// Paths must contain lowercase high_noise / low_noise; T5 is Q4 GGUF; VAE is Wan2.1.
func buildWanA14BCudaPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if err := wanA14BCudaPlatformErr(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repo, "scripts", "video", "wan_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("wan wrapper script not found at %s", scriptPath)
	}

	ckpt := expandUserPath(modality.PathFor(cfg, "wan_a14b_ckpt"))
	if ckpt == "" {
		ckpt = expandUserPath("~/.zerollama/third_party/wan/Wan2.2-A14B-GGUF")
	}
	venv := expandUserPath(modality.PathFor(cfg, "wan_a14b_venv"))
	if venv == "" {
		venv = filepath.Join(filepath.Dir(ckpt), "venv-a14b")
	}
	t5 := expandUserPath(modality.PathFor(cfg, "wan_a14b_t5"))
	if t5 == "" {
		t5 = filepath.Join(ckpt, "umt5-xxl-encoder-Q4_K_M.gguf")
	}
	vae := expandUserPath(modality.PathFor(cfg, "wan_a14b_vae"))
	if vae == "" {
		vae = filepath.Join(ckpt, "Wan2.1_VAE.safetensors")
	}

	variant := "t2v"
	if isWanA14BI2VProfile(vcfg.Profile) {
		variant = "i2v"
	}
	highNoise, lowNoise, err := resolveWanA14BQ4Experts(ckpt, variant)
	if err != nil {
		return wanVideoJobPayload{}, err
	}
	if !strings.Contains(strings.ToLower(highNoise), "high_noise") {
		return wanVideoJobPayload{}, fmt.Errorf("high-noise GGUF path must contain \"high_noise\" (got %s); install places weights under high_noise_model/", highNoise)
	}
	if !strings.Contains(strings.ToLower(lowNoise), "low_noise") {
		return wanVideoJobPayload{}, fmt.Errorf("low-noise GGUF path must contain \"low_noise\" (got %s); install places weights under low_noise_model/", lowNoise)
	}
	if st, err := os.Stat(t5); err != nil || st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("A14B T5 GGUF missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b", t5)
	}
	if st, err := os.Stat(vae); err != nil || st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("A14B Wan2.1 VAE missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b", vae)
	}
	pythonBin := filepath.Join(venv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("A14B venv python missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b", pythonBin)
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = wanA14BDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = wanA14BDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = wanA14BDefaultSteps
	}
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = wanA14BTimeoutSec
	}
	outputPath := videoArtifactPath("{job_id}")
	w, h, ok := parseStrictWxH(size)
	if !ok || w*h > wanA14BMaxArea {
		w, h = 480, 832
	}

	env := map[string]string{
		"WAN_PROFILE":            vcfg.Profile,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               fmt.Sprintf("%dx%d", w, h),
		"WAN_WIDTH":              strconv.Itoa(w),
		"WAN_HEIGHT":             strconv.Itoa(h),
		"WAN_FRAMES":             strconv.Itoa(frames),
		"WAN_STEPS":              strconv.Itoa(steps),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_VENV":               venv,
		"WAN_PYTHON":             pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"WAN_A14B_VARIANT":       variant,
		"WAN_A14B_HIGH_NOISE":    highNoise,
		"WAN_A14B_LOW_NOISE":     lowNoise,
		"WAN_A14B_T5":            t5,
		"WAN_A14B_VAE":           vae,
		"WAN_CKPT_DIR":           ckpt,
		"WAN_REPO":               ckpt, // DiffSynth path; generate.py unused
		"WAN_OFFLOAD_MODEL":      "true",
		"WAN_T5_CPU":             "true",
		"WAN_MMGP":               "0",
		// Force SDPA: DiffSynth AttnImpl.AUTO can pick flash-attn and abort on SM120.
		"WAN_FORCE_SDPA":      "1",
		"WAN_UNLOAD_T5":       "0",
		"WAN_VAE_CPU":         "0",
		"VIDEO_OUTPUT_PATH":   outputPath,
		"VIDEO_FRAMES":        strconv.Itoa(frames),
		"VIDEO_SIZE":          fmt.Sprintf("%dx%d", w, h),
		"VIDEO_VRAM_NEED_MIB": "12000",
	}
	applyWanHostPlanEnv(env, planWanHost(vcfg))
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if keyframeDir != "" {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["WAN_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["WAN_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
			env["WAN_A14B_INPUT_IMAGE"] = first
		}
	}
	if isWanA14BI2VProfile(vcfg.Profile) && env["WAN_A14B_INPUT_IMAGE"] == "" {
		return wanVideoJobPayload{}, errors.New("wan2.2-i2v-a14b requires a staged input image")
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

// resolveWanA14BQ4Experts finds High/Low noise Q4 GGUF under ckpt/{t2v|i2v}/high_noise_model|low_noise_model/.
func resolveWanA14BQ4Experts(ckpt, variant string) (high, low string, err error) {
	base := filepath.Join(ckpt, variant)
	highDir := filepath.Join(base, "high_noise_model")
	lowDir := filepath.Join(base, "low_noise_model")
	high = firstGGUFInDir(highDir)
	low = firstGGUFInDir(lowDir)
	if high == "" || low == "" {
		return "", "", fmt.Errorf("A14B Q4 experts missing under %s/{high_noise_model,low_noise_model} — run ./scripts/video/install_wan_video.sh --profile a14b", base)
	}
	return high, low, nil
}

func firstGGUFInDir(dir string) string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		n := strings.ToLower(e.Name())
		if strings.HasSuffix(n, ".gguf") {
			return filepath.Join(dir, e.Name())
		}
	}
	return ""
}

// buildWanA14BMLXPayload builds run_script env for PocketAI / MLX bf16 A14B on 128GB UMA.
func buildWanA14BMLXPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if err := wanA14BMLXPlatformErr(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repo, "scripts", "video", "wan_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("wan wrapper script not found at %s", scriptPath)
	}

	modelDir := expandUserPath(modality.PathFor(cfg, "wan_a14b_mlx_dir"))
	if modelDir == "" {
		modelDir = expandUserPath("~/.zerollama/third_party/wan/Wan2.2-T2V-A14B-MLX")
	}
	venv := expandUserPath(modality.PathFor(cfg, "wan_a14b_mlx_venv"))
	if venv == "" {
		venv = filepath.Join(filepath.Dir(modelDir), "venv-a14b-mlx")
	}
	if st, err := os.Stat(modelDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("A14B MLX dir missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b-mlx", modelDir)
	}
	bf16Dir := filepath.Join(modelDir, "bf16")
	if st, err := os.Stat(bf16Dir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("A14B MLX bf16 weights missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b-mlx", bf16Dir)
	}
	pythonBin := filepath.Join(venv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("A14B MLX venv python missing at %s — run ./scripts/video/install_wan_video.sh --profile a14b-mlx", pythonBin)
	}
	cli := filepath.Join(venv, "bin", "pocketai-wan-video")
	if _, err := os.Stat(cli); err != nil {
		cli = "" // wrapper falls back to python -m
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = wanA14BMLXDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = wanA14BDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = wanA14BDefaultSteps
	}
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = wanA14BMLXTimeoutSec
	}
	outputPath := videoArtifactPath("{job_id}")
	w, h, ok := parseStrictWxH(size)
	if !ok || w*h > wanA14BMaxArea {
		w, h = 832, 480
	}

	env := map[string]string{
		"WAN_PROFILE":            vcfg.Profile,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               fmt.Sprintf("%dx%d", w, h),
		"WAN_WIDTH":              strconv.Itoa(w),
		"WAN_HEIGHT":             strconv.Itoa(h),
		"WAN_FRAMES":             strconv.Itoa(frames),
		"WAN_STEPS":              strconv.Itoa(steps),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_VENV":               venv,
		"WAN_PYTHON":             pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"WAN_A14B_MLX_DIR":       modelDir,
		"WAN_A14B_MLX_MODEL":     "bf16",
		"WAN_CKPT_DIR":           modelDir,
		"WAN_REPO":               modelDir,
		"WAN_MMGP":               "0",
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             fmt.Sprintf("%dx%d", w, h),
	}
	if cli != "" {
		env["WAN_A14B_MLX_CLI"] = cli
	}
	applyWanHostPlanEnv(env, planWanHost(vcfg))
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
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

// applyWanA14BDefaults fills unset frames, steps, and size before the shared
// resolver chain. The MLX tag's name contains "mlx", which used to match ltx-mlx.
func applyWanA14BDefaults(cfg *model.VideoGenerationConfig) {
	if cfg == nil || !isWanA14BProfile(cfg.Profile) {
		return
	}
	if cfg.Frames <= 0 {
		cfg.Frames = wanA14BDefaultFrames
	}
	if cfg.Steps <= 0 {
		cfg.Steps = wanA14BDefaultSteps
	}
	if strings.TrimSpace(cfg.Size) == "" {
		if isWanA14BMLXProfile(cfg.Profile) {
			cfg.Size = wanA14BMLXDefaultSize
		} else {
			cfg.Size = wanA14BDefaultSize
		}
	}
}

// wanA14BGPUInventory returns visible GPU count and largest TotalMemory in bytes.
// Overridable for tests.
var wanA14BGPUInventory = largestVisibleGPU

// admitWanA14BGPU refuses when the largest visible GPU is under ~14 GiB.
// One Q4 expert needs a 16GB-class card; smaller consumer cards are 503.
func admitWanA14BGPU(cfg model.VideoGenerationConfig) error {
	gpus, largestBytes := wanA14BGPUInventory()
	if gpus == 0 {
		return fmt.Errorf("wan2.2-*-a14b Q4 requires a CUDA GPU (≥%d GiB); none discovered", wanA14BMinGPUGiB)
	}
	need := uint64(wanA14BMinGPUGiB) * format.GibiByte
	if largestBytes < need {
		return fmt.Errorf("wan2.2-*-a14b Q4 needs ≥%d GiB VRAM (16GB-class card); largest visible is %s", wanA14BMinGPUGiB, format.HumanBytes2(largestBytes))
	}
	_ = cfg
	return nil
}

// admitWanA14BHostRAM: installed ≥40 GiB and free ≥28 GiB (both Q4 experts on CPU).
func admitWanA14BHostRAM(cfg model.VideoGenerationConfig) error {
	_ = cfg
	return admitHostRAMFloor(hostRAMFloor{
		warnName:    "wan a14b host admission",
		minTotalGiB: wanA14BMinHostGiB,
		minFreeGiB:  wanA14BMinFreeHostGiB,
		overrideEnv: "ZEROLLAMA_WAN_MIN_HOST_RAM_GIB",
		forceEnv:    "ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE",
		raiseTotal:  true,
		totalErr: func(need int, have string) error {
			return fmt.Errorf("host RAM too small for wan2.2-*-a14b Q4: need ≥%d GiB total (have %s); both Q4 experts stage on CPU before one moves to GPU", need, have)
		},
		freeErr: func(need int, have string) error {
			return fmt.Errorf("insufficient free host RAM for wan2.2-*-a14b Q4: need ≥%d GiB MemAvailable (have %s) for dual Q4 expert staging", need, have)
		},
	})
}

// admitWanA14BMLXHostRAM: Darwin unified memory ≥96 GiB installed and ≥48 GiB free.
func admitWanA14BMLXHostRAM(cfg model.VideoGenerationConfig) error {
	_ = cfg
	return admitHostRAMFloor(hostRAMFloor{
		warnName:    "wan a14b-mlx host admission",
		minTotalGiB: wanA14BMLXMinHostGiB,
		minFreeGiB:  wanA14BMLXMinFreeHostGiB,
		overrideEnv: "ZEROLLAMA_WAN_MIN_HOST_RAM_GIB",
		forceEnv:    "ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE",
		raiseTotal:  true,
		totalErr: func(need int, have string) error {
			return fmt.Errorf("unified memory too small for wan2.2-t2v-a14b-mlx: need ≥%d GiB (have %s); bf16 A14B wants a 128GB Apple Silicon box", need, have)
		},
		freeErr: func(need int, have string) error {
			return fmt.Errorf("insufficient free unified memory for wan2.2-t2v-a14b-mlx: need ≥%d GiB available (have %s) for bf16 A14B at 832×480", need, have)
		},
	})
}
