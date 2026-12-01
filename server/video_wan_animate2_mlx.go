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
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

// Wan-Animate-2 MLX on Darwin UMA (A2-5). CUDA tag wan2.2-animate-2-14b stays Darwin 400.

const (
	wanProfile22Animate2MLX = "wan2.2-animate-2-mlx"
	// Portrait same-area as the A2-4 512×288 peak (33.5 GiB). Landscape 512×288
	// squashes demo1 / typical character stills. Empty size → CLI fit_canvas.
	wanAnimate2MLXDefaultSize   = "288x512"
	wanAnimate2MLXDefaultFrames = 37 // segment / clip_len (4n+1); drive length = max_seconds
	wanAnimate2MLXDefaultSteps  = 10 // distilled UniPC
	wanAnimate2MLXDefaultFPS    = 16 // distilled; not CUDA Animate-2's 24
	wanAnimate2MLXMinHostGiB     = 64 // A2-4 peak ~33.5 GiB MLX; 64GB UMA floor
	wanAnimate2MLXMinFreeHostGiB = 40
	wanAnimate2MLXMaxArea        = 832 * 480
	wanAnimate2MLXTimeoutSec     = 7200
)

// isWanAnimate2MLXProfile is Animate-2 on Apple Silicon via the animate2-mlx lab engine.
func isWanAnimate2MLXProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22Animate2MLX || p == "animate-2-mlx" || p == "animate2-mlx"
}

func errWanAnimate2MLXUnsupportedPlatform() error {
	if runtime.GOOS != "darwin" {
		return errors.New("wan2.2-animate-2-mlx requires Darwin / Apple Silicon UMA; use wan2.2-animate-2-14b on NVIDIA")
	}
	return nil
}

// Overridable in tests so Linux CI can assemble the MLX payload path.
var wanAnimate2MLXPlatformErr = errWanAnimate2MLXUnsupportedPlatform

func validateWanAnimate2MLXPlan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if err := wanAnimate2MLXPlatformErr(); err != nil {
		return err
	}
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan2.2-animate-2-mlx; use options.reference_image and options.driving_video")
		}
		if mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode"))); mode != "" {
			return errors.New("options.animate_mode is not used for wan2.2-animate-2-mlx")
		}
		if _, ok := opts["refert_num"]; ok {
			return errors.New("options.refert_num is not used for wan2.2-animate-2-mlx")
		}
	}
	if err := validateWanAnimateMaxSeconds(opts); err != nil {
		return err
	}
	if cfg.Frames > 0 && cfg.Frames%4 != 1 {
		return fmt.Errorf("options.frames must be 4n+1 for Animate-2 MLX (got %d; default %d)", cfg.Frames, wanAnimate2MLXDefaultFrames)
	}
	return validateWanAnimate2MLXSize(cfg.Size)
}

func validateWanAnimate2MLXSize(size string) error {
	s := strings.TrimSpace(size)
	if s == "" {
		return nil
	}
	w, h, ok := parseStrictWxH(s)
	if !ok {
		return fmt.Errorf("invalid size %q for Animate-2 MLX (want WIDTHxHEIGHT, e.g. 512x288)", size)
	}
	if w%16 != 0 || h%16 != 0 {
		return fmt.Errorf("Animate-2 MLX size must be multiples of 16 (got %dx%d)", w, h)
	}
	if w*h > wanAnimate2MLXMaxArea {
		return fmt.Errorf("Animate-2 MLX canvas max area is %d (832x480); got %dx%d — 720p stays closed until a higher memory rematch", wanAnimate2MLXMaxArea, w, h)
	}
	return nil
}

// applyWanAnimate2MLXDefaults fills unset frames/steps for the MLX tag.
// Size stays empty so the CLI can fit_canvas (preserve drive aspect ≤832×480 area).
// Clients that set size (e.g. 288x512) keep that exact canvas.
func applyWanAnimate2MLXDefaults(cfg *model.VideoGenerationConfig) {
	if cfg == nil || !isWanAnimate2MLXProfile(cfg.Profile) {
		return
	}
	if cfg.Frames <= 0 {
		cfg.Frames = wanAnimate2MLXDefaultFrames
	}
	if cfg.Steps <= 0 {
		cfg.Steps = wanAnimate2MLXDefaultSteps
	}
}

// buildWanAnimate2MLXPayload builds run_script env for the animate2-mlx lab engine.
func buildWanAnimate2MLXPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string, opts map[string]any) (wanVideoJobPayload, error) {
	if err := wanAnimate2MLXPlatformErr(); err != nil {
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

	mlxDir := expandUserPath(modality.PathFor(cfg, "wan_animate2_mlx_dir"))
	if mlxDir == "" {
		mlxDir = expandUserPath("~/.zerollama/third_party/wan/animate2-mlx")
	}
	venv := expandUserPath(modality.PathFor(cfg, "wan_animate2_mlx_venv"))
	if venv == "" {
		// Lab smokes use the Spielberg venv (MLX + imageio-ffmpeg). Prefer that if present.
		spielberg := expandUserPath("~/.zerollama/third_party/wan/spielberg/.venv")
		if st, err := os.Stat(filepath.Join(spielberg, "bin", "python3")); err == nil && !st.IsDir() {
			venv = spielberg
		} else {
			venv = filepath.Join(filepath.Dir(mlxDir), "venv-animate2-mlx")
		}
	}
	if st, err := os.Stat(mlxDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Animate-2 MLX dir missing at %s — convert weights under animate2-mlx/mlx/ (A2-1)", mlxDir)
	}
	dit := filepath.Join(mlxDir, "mlx", "animate2_dit.safetensors")
	if st, err := os.Stat(dit); err != nil || st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Animate-2 MLX DiT missing at %s — run A2-1 convert", dit)
	}
	pythonBin := filepath.Join(venv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("Animate-2 MLX venv python missing at %s", pythonBin)
	}

	size := strings.TrimSpace(vcfg.Size)
	autoFit := size == ""
	if !autoFit {
		if err := validateWanAnimate2MLXSize(size); err != nil {
			return wanVideoJobPayload{}, err
		}
	}
	clipLen := vcfg.Frames // CUDA: frames = segment length; drive length = max_seconds
	if clipLen <= 0 {
		clipLen = wanAnimate2MLXDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = wanAnimate2MLXDefaultSteps
	}
	fps := wanAnimate2MLXDefaultFPS
	if opts != nil {
		if v, ok := opts["fps"]; ok {
			if n := intFromAny(v, wanAnimate2MLXDefaultFPS); n > 0 {
				fps = n
			}
		}
	}
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = wanAnimate2MLXTimeoutSec
	}
	outputPath := videoArtifactPath("{job_id}")
	w, h := 0, 0
	sizeLabel := "auto"
	if !autoFit {
		var ok bool
		w, h, ok = parseStrictWxH(size)
		if !ok || w*h > wanAnimate2MLXMaxArea {
			w, h = 288, 512
		}
		sizeLabel = fmt.Sprintf("%dx%d", w, h)
	}

	env := map[string]string{
		"WAN_PROFILE":            vcfg.Profile,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               sizeLabel,
		"WAN_WIDTH":              strconv.Itoa(w),
		"WAN_HEIGHT":             strconv.Itoa(h),
		"WAN_FRAMES":             strconv.Itoa(clipLen), // segment length (legacy env name)
		"WAN_CLIP_LEN":           strconv.Itoa(clipLen),
		"WAN_STEPS":              strconv.Itoa(steps),
		"WAN_FPS":                strconv.Itoa(fps),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_VENV":               venv,
		"WAN_PYTHON":             pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"WAN_ANIMATE2_MLX_DIR":   mlxDir,
		"WAN_CKPT_DIR":           mlxDir,
		"WAN_REPO":               mlxDir,
		"WAN_MMGP":               "0",
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(clipLen),
		"VIDEO_SIZE":             sizeLabel,
	}
	applyWanAnimate2JobEnv(env, vcfg, opts, keyframeDir)
	// applyWanAnimate2JobEnv uses CUDA Animate-2 FPS (24) + guide (3.0). Re-assert MLX.
	env["WAN_WIDTH"] = strconv.Itoa(w)
	env["WAN_HEIGHT"] = strconv.Itoa(h)
	env["WAN_SIZE"] = sizeLabel
	env["VIDEO_SIZE"] = sizeLabel
	env["WAN_FRAMES"] = strconv.Itoa(clipLen)
	env["WAN_CLIP_LEN"] = strconv.Itoa(clipLen)
	env["VIDEO_FRAMES"] = strconv.Itoa(clipLen)
	env["WAN_STEPS"] = strconv.Itoa(steps)
	env["WAN_FPS"] = strconv.Itoa(fps)
	env["WAN_SAMPLE_GUIDE_SCALE"] = "1.0"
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
		VideoSize:   sizeLabel,
	}, nil
}

// admitWanAnimate2MLXHostRAM: Darwin unified memory ≥64 GiB installed and ≥40 GiB free.
func admitWanAnimate2MLXHostRAM(cfg model.VideoGenerationConfig) error {
	_ = cfg
	return admitHostRAMFloor(hostRAMFloor{
		warnName:    "wan animate2-mlx host admission",
		minTotalGiB: wanAnimate2MLXMinHostGiB,
		minFreeGiB:  wanAnimate2MLXMinFreeHostGiB,
		overrideEnv: "ZEROLLAMA_WAN_MIN_HOST_RAM_GIB",
		forceEnv:    "ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE",
		raiseTotal:  true,
		totalErr: func(need int, have string) error {
			return fmt.Errorf("unified memory too small for wan2.2-animate-2-mlx: need ≥%d GiB (have %s); distilled Q4 Animate-2 wants a 64GB+ Apple Silicon box", need, have)
		},
		freeErr: func(need int, have string) error {
			return fmt.Errorf("insufficient free unified memory for wan2.2-animate-2-mlx: need ≥%d GiB available (have %s) for MLX DiT + activations", need, have)
		},
	})
}
