package server

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

func TestClampWanFrames16g(t *testing.T) {
	cfg := model.VideoGenerationConfig{VRAMTier: "16g", Profile: wanProfile22TI2V5B}
	if got := clampWanFrames(cfg, 200, 49); got != wan22MaxFrames16g {
		t.Fatalf("expected cap %d, got %d", wan22MaxFrames16g, got)
	}
	cfg.Profile = wanProfile21T2V13B
	if got := clampWanFrames(cfg, 80, 49); got != 49 {
		t.Fatalf("expected cap 49 for 1.3b, got %d", got)
	}
	cfg.Profile = hunyuanProfile15T2V
	if got := clampWanFrames(cfg, 200, 121); got != 200 {
		t.Fatalf("hunyuan 16g must not inherit the Wan frame clamp, got %d", got)
	}
	cfg.Profile = wanProfile22T2VA14B
	cfg.VRAMTier = "16g"
	if got := clampWanFrames(cfg, 200, wanA14BDefaultFrames); got != wanA14BDefaultFrames {
		t.Fatalf("A14B 16g clamp: got %d", got)
	}
	// Manifest may raise the 16g ceiling above the profile default.
	cfg.Profile = wanProfile22TI2V5B
	if got := clampWanFrames(cfg, 100, 90); got != 90 {
		t.Fatalf("expected manifest ceiling 90, got %d", got)
	}
}

func TestWanMMGPDefaults(t *testing.T) {
	t.Setenv("ZEROLLAMA_WAN_MMGP", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP_PROFILE", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP_QUANTIZE", "")

	ti2v := model.VideoGenerationConfig{VRAMTier: "16g", Profile: wanProfile22TI2V5B}
	if got := wanMMGP(ti2v); got != "1" {
		t.Fatalf("16g ti2v WAN_MMGP: got %q want 1", got)
	}
	if got := wanMMGPProfile(ti2v); got != "5" {
		t.Fatalf("16g ti2v profile: got %q want 5", got)
	}
	if got := wanMMGPQuantize(ti2v); got != "0" {
		t.Fatalf("quantize default: got %q want 0", got)
	}

	t2v := model.VideoGenerationConfig{VRAMTier: "16g", Profile: wanProfile21T2V13B}
	if got := wanMMGP(t2v); got != "0" {
		t.Fatalf("16g t2v should not default mmgp: got %q", got)
	}

	t.Setenv("ZEROLLAMA_WAN_MMGP", "0")
	if got := wanMMGP(ti2v); got != "0" {
		t.Fatalf("opt-out: got %q", got)
	}
}

func TestBuildWanVideoPayloadTI2VMMGP(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_WAN_MMGP", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP_PROFILE", "")
	t.Setenv("ZEROLLAMA_WAN_VAE_CPU", "")
	t.Setenv("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB", "")
	t.Setenv("ZEROLLAMA_WAN_OMP_NUM_THREADS", "2")
	t.Setenv("ZEROLLAMA_WAN_RLIMIT_AS_GIB", "0")

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_repo":     filepath.Join(t.TempDir(), "Wan2.2"),
			"wan_ckpt_dir": filepath.Join(t.TempDir(), "ckpt"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile22TI2V5B,
			VRAMTier:   "16g",
			Size:       "1280x704",
			Frames:     17,
			Steps:      8,
			TimeoutSec: 600,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_ckpt_dir"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_ckpt_dir"], "dummy.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	wantVenv := filepath.Join(filepath.Dir(cfg.BackendPaths["wan_repo"]), "venv")
	if err := os.MkdirAll(filepath.Join(wantVenv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wantVenv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-ti2v-5b", "a cat", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_MMGP"] != "1" {
		t.Fatalf("WAN_MMGP: got %q want 1", payload.Env["WAN_MMGP"])
	}
	if payload.Env["WAN_MMGP_PROFILE"] != "5" {
		t.Fatalf("WAN_MMGP_PROFILE: got %q want 5", payload.Env["WAN_MMGP_PROFILE"])
	}
	if payload.Env["WAN_MMGP_QUANTIZE"] != "0" {
		t.Fatalf("WAN_MMGP_QUANTIZE: got %q want 0", payload.Env["WAN_MMGP_QUANTIZE"])
	}
	if payload.Env["WAN_VAE_CPU"] != "0" {
		t.Fatalf("under mmgp WAN_VAE_CPU should be GPU (0): got %q", payload.Env["WAN_VAE_CPU"])
	}
	if payload.Env["WAN_ALLOW_GPU_VAE"] != "1" {
		t.Fatalf("WAN_ALLOW_GPU_VAE: got %q want 1", payload.Env["WAN_ALLOW_GPU_VAE"])
	}
	if payload.Env["OMP_NUM_THREADS"] == "" {
		t.Fatal("expected OMP_NUM_THREADS containment")
	}
	if payload.Env["WAN_CONVERT_MODEL_DTYPE"] != "true" {
		t.Fatalf("WAN_CONVERT_MODEL_DTYPE: got %q", payload.Env["WAN_CONVERT_MODEL_DTYPE"])
	}
}

func TestBuildWanVideoPayload(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_repo":     filepath.Join(t.TempDir(), "Wan2.1"),
			"wan_ckpt_dir": filepath.Join(t.TempDir(), "ckpt"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile21T2V13B,
			VRAMTier:   "16g",
			Size:       "832x480",
			Frames:     49,
			Steps:      25,
			TimeoutSec: 100,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_ckpt_dir"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_ckpt_dir"], "dummy.pth"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	wantVenv := filepath.Join(filepath.Dir(cfg.BackendPaths["wan_repo"]), "venv")
	if err := os.MkdirAll(filepath.Join(wantVenv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wantVenv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	submittedAt := time.Date(2026, 5, 27, 12, 0, 0, 0, time.UTC)
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.1-t2v", "a cat on stage", nil, submittedAt, "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Timeout != 100 {
		t.Fatalf("timeout: got %d want 100", payload.Timeout)
	}
	if payload.Env["WAN_PROMPT"] != "a cat on stage" {
		t.Fatalf("prompt env: %q", payload.Env["WAN_PROMPT"])
	}
	if payload.OutputPath != filepath.Join(videoArtifactRoot(), "{job_id}.mp4") {
		t.Fatalf("output path: %s", payload.OutputPath)
	}
	if payload.Env["WAN_VENV"] != wantVenv {
		t.Fatalf("WAN_VENV: got %q want %q", payload.Env["WAN_VENV"], wantVenv)
	}
	wantPython := filepath.Join(wantVenv, "bin", "python3")
	if payload.PythonBin != wantPython {
		t.Fatalf("python_bin: got %q want %q", payload.PythonBin, wantPython)
	}
	if payload.Env["WAN_PYTHON"] != wantPython {
		t.Fatalf("WAN_PYTHON: got %q want %q", payload.Env["WAN_PYTHON"], wantPython)
	}
	if payload.VideoModel != "wan2.1-t2v" || payload.VideoSize != "832x480" {
		t.Fatalf("metadata: model=%q size=%q", payload.VideoModel, payload.VideoSize)
	}
	if payload.SubmittedAt != submittedAt.Format(time.RFC3339) {
		t.Fatalf("submitted_at: got %q", payload.SubmittedAt)
	}
	if payload.Env["WAN_CONVERT_MODEL_DTYPE"] != "" {
		t.Fatalf("WAN_CONVERT_MODEL_DTYPE should not be set for 2.1 profile")
	}
	if payload.Env["WAN_SUBPROCESS_TIMEOUT"] != "100" {
		t.Fatalf("WAN_SUBPROCESS_TIMEOUT: got %q", payload.Env["WAN_SUBPROCESS_TIMEOUT"])
	}
	if _, ok := payload.Env["WAN_PRECISION"]; ok {
		t.Fatalf("WAN_PRECISION should not be passed (unused by wrapper)")
	}
}

func TestBuildWanVideoPayloadC(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	t.Setenv("UMA_SOCK", "")
	t.Setenv("UMA_WAN_LOCAL", "")

	cli := filepath.Join(t.TempDir(), "video-cli")
	if err := os.WriteFile(cli, []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	vocab := filepath.Join(t.TempDir(), "umt5.vocab")
	if err := os.WriteFile(vocab, []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"video_cli":    cli,
			"wan_repo":     filepath.Join(t.TempDir(), "Wan2.1"),
			"wan_ckpt_dir": filepath.Join(t.TempDir(), "ckpt"),
			"wan_c_vocab":  vocab,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile21T2V13B,
			Size:       "832x480",
			Frames:     49,
			Steps:      25,
			TimeoutSec: 100,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_ckpt_dir"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_ckpt_dir"], "dummy.pth"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}

	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.1-t2v-c:lab", "a cat on stage", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "wan_c_generate.py") {
		t.Fatalf("script: %s", payload.ScriptPath)
	}
	if payload.Env["VIDEO_FAMILY"] != "wan" {
		t.Fatalf("family: %s", payload.Env["VIDEO_FAMILY"])
	}
	if payload.Env["VIDEO_CLI"] != cli {
		t.Fatalf("cli: %s", payload.Env["VIDEO_CLI"])
	}
	if payload.Env["WAN_C_VOCAB"] != vocab {
		t.Fatalf("vocab: %s", payload.Env["WAN_C_VOCAB"])
	}
	if runtime.GOOS == "darwin" && payload.Env["UMA_WAN_LOCAL"] != "1" {
		t.Fatalf("darwin UMA_WAN_LOCAL=%q want 1", payload.Env["UMA_WAN_LOCAL"])
	}
}

func TestSafeVideoArtifactPath(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	root := videoArtifactRoot()
	if err := os.MkdirAll(root, 0o755); err != nil {
		t.Fatal(err)
	}

	f := filepath.Join(root, "abc.mp4")
	if err := os.WriteFile(f, []byte("fake"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := safeVideoArtifactPath(f); err != nil {
		t.Fatalf("expected ok: %v", err)
	}
	if _, err := safeVideoArtifactPath("/etc/passwd"); err == nil {
		t.Fatal("expected reject outside root")
	}
}

func TestVideoFromTrainingJobMapping(t *testing.T) {
	job := map[string]any{
		"jobId":       "deadbeef",
		"status":      "running",
		"progress":    42.0,
		"submittedAt": "2026-05-27T12:00:00Z",
		"videoModel":  "wan2.1-t2v",
		"videoSize":   "832x480",
	}
	raw, _ := json.Marshal(job)
	v, err := openai.VideoFromTrainingJob(raw)
	if err != nil {
		t.Fatal(err)
	}
	if v.ID != "deadbeef" {
		t.Fatalf("expected id deadbeef, got %q", v.ID)
	}
	if v.Status != "in_progress" || v.Progress != 42 {
		t.Fatalf("unexpected video: %+v", v)
	}
	if v.Model != "wan2.1-t2v" || v.Size != "832x480" {
		t.Fatalf("metadata: model=%q size=%q", v.Model, v.Size)
	}
	if v.CreatedAt != 1779883200 {
		t.Fatalf("created_at: got %d", v.CreatedAt)
	}

	cancelled, _ := json.Marshal(map[string]any{
		"jobId":  "cafe",
		"status": "cancelled",
		"error":  "user cancelled",
	})
	cv, err := openai.VideoFromTrainingJob(cancelled)
	if err != nil {
		t.Fatal(err)
	}
	if cv.Status != "cancelled" {
		t.Fatalf("cancelled status: got %q", cv.Status)
	}
	if cv.Error == nil || cv.Error.Code != "video_generation_cancelled" {
		t.Fatalf("cancelled error: %+v", cv.Error)
	}
}

func TestCompletedVideoOutputPath(t *testing.T) {
	dir := t.TempDir()
	out := filepath.Join(dir, "x.mp4")
	if err := os.WriteFile(out, []byte("v"), 0o644); err != nil {
		t.Fatal(err)
	}
	// wire shape: resultJson is a JSON-encoded string (not an inline object)
	resultJSON, _ := json.Marshal(map[string]any{"output_path": out, "status": "ok"})
	job := []byte(`{"status":"completed","resultJson":` + jsonString(string(resultJSON)) + `}`)
	p, _, err := completedVideoOutputFromJob(job)
	if err != nil || p != out {
		t.Fatalf("got %q err %v", p, err)
	}
}

func TestDeferredTrainingJobStatusNotFound(t *testing.T) {
	s := &Server{}
	_, err := s.deferredTrainingJobStatusJSON(context.Background(), "defer-deadbeef")
	if err == nil {
		t.Fatal("expected error")
	}
	if !errors.Is(err, trainingworker.ErrJobNotFound) {
		t.Fatalf("expected ErrJobNotFound, got %v", err)
	}
}

func jsonString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}

func findRepoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "training.py")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("training.py not found")
		}
		dir = parent
	}
}

func TestClampLtxFrames(t *testing.T) {
	cfg := model.VideoGenerationConfig{VRAMTier: "16g", Profile: ltxProfile13BDistill}
	if got := clampLtxFrames(cfg, 20, 17); got != 17 {
		t.Fatalf("snap: got %d want 17", got)
	}
	if got := clampLtxFrames(cfg, 25, 17); got != 25 {
		t.Fatalf("legal: got %d want 25", got)
	}
	if got := clampLtxFrames(cfg, 200, 17); got != 41 {
		t.Fatalf("16g cap: got %d want 41", got)
	}
	cfg25 := model.VideoGenerationConfig{VRAMTier: "48g", Profile: ltxProfile25Distill}
	if got := clampLtxFrames(cfg25, 200, 97); got != 193 {
		t.Fatalf("ltx2.5 snap: got %d want 193", got)
	}
}

func TestIsLtx2BProfileExcludesLtx25(t *testing.T) {
	if isLtx2BProfile(ltxProfile25Distill) {
		t.Fatal("ltx2.5 must not match isLtx2BProfile")
	}
	if !isLtx25Profile(ltxProfile25Distill) {
		t.Fatal("want isLtx25Profile")
	}
	if !isLtx2BProfile(ltxProfile2BDistill) {
		t.Fatal("want 2b distilled")
	}
	if ltxWan2GPModelType(ltxProfile25Distill) != "ltx2_25_22B_distilled" {
		t.Fatalf("model type: %s", ltxWan2GPModelType(ltxProfile25Distill))
	}
}

func TestBuildVideoJobPayloadLTX(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_LTX_DRY_RUN", "")
	t.Setenv("ZEROLLAMA_LTX_MMGP_PROFILE", "")

	repo := t.TempDir()
	ckpt := filepath.Join(repo, "ckpts")
	venv := filepath.Join(t.TempDir(), "venv")
	if err := os.MkdirAll(ckpt, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"ltxv_0.9.8_13B_distilled_quanto_bf16_int8.safetensors",
		"ltxv_0.9.7_VAE.safetensors",
	} {
		if err := os.WriteFile(filepath.Join(ckpt, name), make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendLTX},
		BackendPaths: map[string]string{
			"wan2gp_repo":     repo,
			"wan2gp_ckpt_dir": ckpt,
			"wan2gp_venv":     venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    ltxProfile13BDistill,
			VRAMTier:   "16g",
			Size:       "768x512",
			Frames:     17,
			Steps:      6,
			TimeoutSec: 600,
		},
	}

	payload, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltxv-13b-distilled:16g", "long prompt", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "ltx_video_generate.py") {
		t.Fatalf("script: %s", payload.ScriptPath)
	}
	if payload.Env["WAN2GP_REPO"] != repo {
		t.Fatalf("repo env: %s", payload.Env["WAN2GP_REPO"])
	}
	if payload.Env["LTX_MODEL_TYPE"] != "ltxv_distilled" {
		t.Fatalf("model_type: %s", payload.Env["LTX_MODEL_TYPE"])
	}
	if payload.Env["LTX_MMGP_PROFILE"] != "5" {
		t.Fatalf("profile: %s", payload.Env["LTX_MMGP_PROFILE"])
	}
}

func TestBuildVideoJobPayloadLTX2B(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_LTX_DRY_RUN", "")
	t.Setenv("ZEROLLAMA_LTX_MMGP_PROFILE", "")
	t.Setenv("ZEROLLAMA_LTX_MODEL_TYPE", "")

	repo := t.TempDir()
	ckpt := filepath.Join(repo, "ckpts")
	venv := filepath.Join(t.TempDir(), "venv")
	if err := os.MkdirAll(ckpt, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"ltxv-2b-0.9.8-distilled-fp8.safetensors",
		"ltxv_0.9.7_VAE.safetensors",
	} {
		if err := os.WriteFile(filepath.Join(ckpt, name), make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendLTX},
		BackendPaths: map[string]string{
			"wan2gp_repo":     repo,
			"wan2gp_ckpt_dir": ckpt,
			"wan2gp_venv":     venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    ltxProfile2BDistill,
			VRAMTier:   "uma",
			Size:       ltx2bDefaultSize,
			Frames:     17,
			Steps:      8,
			TimeoutSec: 600,
		},
	}

	payload, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltxv-2b-distilled:lab", "a pink-haired anime girl", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["LTX_MODEL_TYPE"] != "ltxv_2b_distilled" {
		t.Fatalf("model_type: %s", payload.Env["LTX_MODEL_TYPE"])
	}
	if payload.Env["LTX_SIZE"] != ltx2bDefaultSize {
		t.Fatalf("size: %s", payload.Env["LTX_SIZE"])
	}
	if payload.Env["LTX_STEPS"] != "8" {
		t.Fatalf("steps: %s", payload.Env["LTX_STEPS"])
	}
	if payload.Env["LTX_MMGP_PROFILE"] != "4" {
		t.Fatalf("mmgp: %s want 4 for non-16g 2B", payload.Env["LTX_MMGP_PROFILE"])
	}
}

func TestErrLtxMLXUnsupportedPlatform(t *testing.T) {
	err := errLtxMLXUnsupportedPlatform()
	if runtime.GOOS == "darwin" {
		if err != nil {
			t.Fatalf("darwin should allow ltx-mlx: %v", err)
		}
		return
	}
	if err == nil {
		t.Fatal("expected non-darwin rejection")
	}
	if !strings.Contains(err.Error(), "not supported on this platform") ||
		!strings.Contains(err.Error(), "ltxv-2b-distilled") ||
		strings.Contains(err.Error(), "install_ltx_mlx.sh —") {
		t.Fatalf("message should say unsupported platform + CUDA tags (not install weights): %v", err)
	}
}

func TestBuildVideoJobPayloadLTXMLX(t *testing.T) {
	if runtime.GOOS != "darwin" {
		t.Skip("ltx-mlx payload build is Darwin-only")
	}
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_LTX_DRY_RUN", "")
	t.Setenv("ZEROLLAMA_LTX_MLX_PYTHON", "")

	dir := t.TempDir()
	modelDir := filepath.Join(dir, "LTX")
	if err := os.MkdirAll(filepath.Join(modelDir, "tokenizer"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(modelDir, "text_encoder"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "tokenizer", "spiece.model"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "text_encoder", "config.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "ltxv-2b-0.9.8-distilled.safetensors"), make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}
	venv := filepath.Join(dir, "venv", "bin")
	if err := os.MkdirAll(venv, 0o755); err != nil {
		t.Fatal(err)
	}
	py := filepath.Join(venv, "python3")
	if err := os.WriteFile(py, []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendLTX},
		BackendPaths: map[string]string{
			"ltx_mlx_model_dir": modelDir,
			"ltx_mlx_venv":      filepath.Dir(venv),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Runner:     "ltx-mlx",
			Profile:    ltxProfile2BMlx,
			Size:       ltxMlxDefaultSize,
			Frames:     17,
			Steps:      4,
			TimeoutSec: 120,
		},
	}
	payload, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltxv-2b-mlx:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "ltx_mlx_generate.py") {
		t.Fatalf("script: %s", payload.ScriptPath)
	}
	if payload.Env["LTX_MLX_MODEL_DIR"] != modelDir {
		t.Fatalf("model dir: %s", payload.Env["LTX_MLX_MODEL_DIR"])
	}
	if payload.Env["LTX_STEPS"] != "4" {
		t.Fatalf("steps: %s", payload.Env["LTX_STEPS"])
	}
	if payload.Env["LTX_MODEL"] != "2b" {
		t.Fatalf("model: %s", payload.Env["LTX_MODEL"])
	}
	if payload.PythonBin != py {
		t.Fatalf("python: %s want %s", payload.PythonBin, py)
	}

	if err := os.MkdirAll(filepath.Join(modelDir, "LTX 13B"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(modelDir, "LTX 13B", "ltxv-13b-0.9.8-distilled.safetensors"), make([]byte, 2048), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.VideoGeneration.Profile = ltxProfile13BMlx
	cfg.VideoGeneration.Size = ""
	cfg.VideoGeneration.Frames = 0
	cfg.VideoGeneration.Steps = 0
	cfg.VideoGeneration.TimeoutSec = 0
	kf := t.TempDir()
	still := filepath.Join(kf, "cel.png")
	if err := os.WriteFile(still, []byte("png"), 0o644); err != nil {
		t.Fatal(err)
	}
	payload13, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltxv-13b-mlx:lab", "a fox", nil, time.Now().UTC(), kf, nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload13.Env["LTX_MODEL"] != "13b" {
		t.Fatalf("13b model: %s", payload13.Env["LTX_MODEL"])
	}
	if payload13.Env["LTX_SIZE"] != ltxMlx13BDefaultSize {
		t.Fatalf("13b size: %s", payload13.Env["LTX_SIZE"])
	}
	if payload13.Env["LTX_STEPS"] != "8" {
		t.Fatalf("13b steps: %s", payload13.Env["LTX_STEPS"])
	}
	if payload13.Env["LTX_FRAMES"] != "41" {
		t.Fatalf("13b frames: %s", payload13.Env["LTX_FRAMES"])
	}
	if payload13.Env["LTX_IMAGE"] != still {
		t.Fatalf("13b image: %s want %s", payload13.Env["LTX_IMAGE"], still)
	}
}

func TestBuildVideoJobPayloadLTX25(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_LTX_DRY_RUN", "")
	t.Setenv("ZEROLLAMA_LTX_MMGP_PROFILE", "")
	t.Setenv("ZEROLLAMA_LTX_MODEL_TYPE", "")

	repo := t.TempDir()
	ckpt := filepath.Join(repo, "ckpts")
	venv := filepath.Join(t.TempDir(), "venv")
	if err := os.MkdirAll(filepath.Join(ckpt, "gemma4-12b-ltx-v1"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
		"ltx-2.5-22b_video_vae_bf16.safetensors",
		"ltx-2.5-22b_audio_vae_bf16.safetensors",
		"gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
		"gemma4-12b-ltx-v1/tokenizer.json",
	} {
		if err := os.WriteFile(filepath.Join(ckpt, name), make([]byte, 2048), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendLTX},
		BackendPaths: map[string]string{
			"wan2gp_repo":     repo,
			"wan2gp_ckpt_dir": ckpt,
			"wan2gp_venv":     venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    ltxProfile25Distill,
			VRAMTier:   "48g",
			Size:       ltx25DefaultSize,
			Frames:     ltx25DefaultFrames,
			Steps:      ltx25DefaultSteps,
			TimeoutSec: 600,
		},
	}
	kf := t.TempDir()
	start := filepath.Join(kf, "a_start.png")
	end := filepath.Join(kf, "z_end.png")
	for _, p := range []string{start, end} {
		if err := os.WriteFile(p, []byte("png"), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	payload, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltx2.5-22b-distilled:48g", "control prompt", nil, time.Now().UTC(), kf, nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["LTX_MODEL_TYPE"] != "ltx2_25_22B_distilled" {
		t.Fatalf("model_type: %s", payload.Env["LTX_MODEL_TYPE"])
	}
	if payload.Env["LTX_IMAGE_START"] != start {
		t.Fatalf("start: %s want %s", payload.Env["LTX_IMAGE_START"], start)
	}
	if payload.Env["LTX_IMAGE_END"] != end {
		t.Fatalf("end: %s want %s", payload.Env["LTX_IMAGE_END"], end)
	}
	if payload.Env["LTX_FPS"] != "24" {
		t.Fatalf("fps: %s", payload.Env["LTX_FPS"])
	}
	if payload.Env["LTX_MMGP_PROFILE"] != "5" {
		t.Fatalf("mmgp: %s", payload.Env["LTX_MMGP_PROFILE"])
	}
}

func TestBuildVideoJobPayloadLTXMissingPaths(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendLTX},
		BackendPaths:     map[string]string{},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile: ltxProfile13BDistill,
			Frames:  17,
			Steps:   6,
		},
	}
	_, err := buildVideoJobPayload(model.BackendLTX, cfg, *cfg.VideoGeneration, "ltxv", "p", nil, time.Now().UTC(), "", nil)
	if err == nil || !strings.Contains(err.Error(), "wan2gp_repo") {
		t.Fatalf("want wan2gp_repo error, got %v", err)
	}
}

func TestBuildVideoJobPayloadH3Tiny(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	dir := t.TempDir()
	cli := filepath.Join(dir, "video-cli")
	if err := os.WriteFile(cli, []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	ckpt := filepath.Join(dir, "MiniMax-H3")
	if err := os.MkdirAll(filepath.Join(ckpt, "FL2VA", "video_vae", "source"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths: map[string]string{
			"video_cli":   cli,
			"h3_ckpt_dir": ckpt,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    h3ProfileTinyT2VA,
			Frames:     5,
			Steps:      2,
			TimeoutSec: 60,
		},
	}
	payload, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "minimax-h3-tiny:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "wan_c_generate.py") {
		t.Fatalf("script: %s", payload.ScriptPath)
	}
	if payload.Env["VIDEO_FAMILY"] != "h3" {
		t.Fatalf("family: %s", payload.Env["VIDEO_FAMILY"])
	}
	if payload.Env["WAN_CKPT_DIR"] != ckpt {
		t.Fatalf("ckpt: %s", payload.Env["WAN_CKPT_DIR"])
	}
	if payload.Env["WAN_FRAMES"] != "5" || payload.Env["WAN_STEPS"] != "2" {
		t.Fatalf("tiny geometry frames=%s steps=%s", payload.Env["WAN_FRAMES"], payload.Env["WAN_STEPS"])
	}
	if payload.Env["WAN_SIZE"] != "32x32" || payload.VideoSize != "32x32" {
		t.Fatalf("tiny size=%s video_size=%s", payload.Env["WAN_SIZE"], payload.VideoSize)
	}
}

func TestBuildVideoJobPayloadH3RelativeCLI(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	cli := filepath.Join(root, "x", "video-c", "video-cli")
	if _, err := os.Stat(cli); err != nil {
		t.Skip("video-cli not built")
	}
	ckpt := t.TempDir()
	if err := os.MkdirAll(filepath.Join(ckpt, "FL2VA", "video_vae", "source"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths: map[string]string{
			"video_cli":   "x/video-c/video-cli",
			"h3_ckpt_dir": ckpt,
		},
		VideoGeneration: &model.VideoGenerationConfig{Profile: h3ProfileTinyT2VA, Steps: 2},
	}
	payload, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "minimax-h3-tiny:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["VIDEO_CLI"] != cli {
		t.Fatalf("cli: %s want %s", payload.Env["VIDEO_CLI"], cli)
	}
}

func TestResolveVideoGenerationConfigH3(t *testing.T) {
	m := &Model{
		Config: model.ConfigV2{
			VideoGeneration: &model.VideoGenerationConfig{Profile: h3ProfileTinyT2VA},
		},
	}
	cfg, err := resolveVideoGenerationConfig(m, openai.VideoCreateRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Frames != h3TinyFrames || cfg.Steps != h3TinyDefaultSteps || cfg.Size != h3TinySize {
		t.Fatalf("got frames=%d steps=%d size=%s", cfg.Frames, cfg.Steps, cfg.Size)
	}
	if cfg.DitLayers != h3DefaultDitLayers {
		t.Fatalf("dit_layers=%d want %d", cfg.DitLayers, h3DefaultDitLayers)
	}
}

func TestResolveVideoGenerationConfigH3768(t *testing.T) {
	m := &Model{
		Config: model.ConfigV2{
			VideoGeneration: &model.VideoGenerationConfig{Profile: h3Profile768T2VA},
		},
	}
	cfg, err := resolveVideoGenerationConfig(m, openai.VideoCreateRequest{Size: "64x64"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Frames != h3TinyFrames || cfg.Steps != h3768DefaultSteps || cfg.Size != h3768Size {
		t.Fatalf("got frames=%d steps=%d size=%s", cfg.Frames, cfg.Steps, cfg.Size)
	}
	if cfg.DitLayers != h3DefaultDitLayers {
		t.Fatalf("dit_layers=%d want %d", cfg.DitLayers, h3DefaultDitLayers)
	}
}

func TestBuildVideoJobPayloadH3768(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	dir := t.TempDir()
	cli := filepath.Join(dir, "video-cli")
	if err := os.WriteFile(cli, []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	ckpt := filepath.Join(dir, "MiniMax-H3")
	if err := os.MkdirAll(filepath.Join(ckpt, "FL2VA", "video_vae", "source"), 0o755); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths: map[string]string{
			"video_cli":   cli,
			"h3_ckpt_dir": ckpt,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    h3Profile768T2VA,
			Size:       h3768Size,
			Frames:     5,
			Steps:      8,
			TimeoutSec: 0,
		},
	}
	payload, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "minimax-h3-768:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_SIZE"] != h3768Size || payload.VideoSize != h3768Size {
		t.Fatalf("size=%s video_size=%s", payload.Env["WAN_SIZE"], payload.VideoSize)
	}
	if payload.Env["WAN_FRAMES"] != "5" || payload.Timeout != h3768TimeoutSec {
		t.Fatalf("frames=%s timeout=%d", payload.Env["WAN_FRAMES"], payload.Timeout)
	}
	if payload.Env["WAN_STEPS"] != "8" || payload.Env["H3_SAMPLER"] != "res_multistep" {
		t.Fatalf("steps=%s sampler=%s", payload.Env["WAN_STEPS"], payload.Env["H3_SAMPLER"])
	}
	if payload.Env["VIDEO_H3_LAYERS"] != strconv.Itoa(h3DefaultDitLayers) {
		t.Fatalf("layers=%s", payload.Env["VIDEO_H3_LAYERS"])
	}
}

func TestBuildVideoJobPayloadH3MissingCLI(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths:     map[string]string{},
		VideoGeneration:  &model.VideoGenerationConfig{Profile: h3ProfileTinyT2VA},
	}
	_, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "h3", "p", nil, time.Now().UTC(), "", nil)
	if err == nil || !strings.Contains(err.Error(), "video_cli") {
		t.Fatalf("want video_cli error, got %v", err)
	}
}

func TestResolveVideoGenerationConfigH3Wan2GP(t *testing.T) {
	m := &Model{
		Config: model.ConfigV2{
			VideoGeneration: &model.VideoGenerationConfig{
				Runner:  h3RunnerWan2GP,
				Profile: h3ProfileFL2VAFull,
			},
		},
	}
	cfg, err := resolveVideoGenerationConfig(m, openai.VideoCreateRequest{})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Frames != h3Wan2GPDefaultFrames || cfg.Steps != h3Wan2GPDefaultSteps || cfg.Size != h3Wan2GPDefaultSize {
		t.Fatalf("got frames=%d steps=%d size=%s", cfg.Frames, cfg.Steps, cfg.Size)
	}
}

func TestBuildVideoJobPayloadH3Wan2GP(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	dir := t.TempDir()
	repo := filepath.Join(dir, "Wan2GP")
	ckpt := filepath.Join(dir, "ckpts")
	venv := filepath.Join(dir, "venv", "bin")
	if err := os.MkdirAll(filepath.Join(repo, "models", "minimax_h3"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(ckpt, "Qwen3-VL-32B-Instruct"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(venv, 0o755); err != nil {
		t.Fatal(err)
	}
	py := filepath.Join(venv, "python3")
	if err := os.WriteFile(py, []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"MiniMax-H3-FL2VA_int8_convrot.safetensors",
		"minimax_h3_video_vae_fp8mix.safetensors",
		"MiniMax-H3-audio_vae_fp32.safetensors",
	} {
		if err := os.WriteFile(filepath.Join(ckpt, name), []byte(strings.Repeat("x", 2048)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(ckpt, "Qwen3-VL-32B-Instruct", "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"), []byte(strings.Repeat("x", 2048)), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths: map[string]string{
			"wan2gp_repo":     repo,
			"wan2gp_ckpt_dir": ckpt,
			"wan2gp_venv":     filepath.Join(dir, "venv"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Runner:     h3RunnerWan2GP,
			Profile:    h3ProfileFL2VAFull,
			Size:       h3Wan2GPDefaultSize,
			Frames:     h3Wan2GPDefaultFrames,
			Steps:      h3Wan2GPDefaultSteps,
			TimeoutSec: 120,
		},
	}
	payload, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "minimax-h3-fl2va:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "h3_video_generate.py") {
		t.Fatalf("script: %s", payload.ScriptPath)
	}
	if payload.Env["H3_MODEL_TYPE"] != "minimax_h3_fl2va" {
		t.Fatalf("model_type: %s", payload.Env["H3_MODEL_TYPE"])
	}
	if payload.Env["WAN2GP_REPO"] != repo || payload.Env["WAN2GP_CKPT_DIR"] != ckpt {
		t.Fatalf("paths repo=%s ckpt=%s", payload.Env["WAN2GP_REPO"], payload.Env["WAN2GP_CKPT_DIR"])
	}
	if payload.PythonBin != py {
		t.Fatalf("python: %s want %s", payload.PythonBin, py)
	}
	if payload.Env["H3_FRAMES"] != "17" || payload.Env["H3_STEPS"] != "8" {
		t.Fatalf("frames=%s steps=%s", payload.Env["H3_FRAMES"], payload.Env["H3_STEPS"])
	}
}

func TestBuildVideoJobPayloadH3Wan2GPPruned(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	dir := t.TempDir()
	repo := filepath.Join(dir, "Wan2GP")
	ckpt := filepath.Join(dir, "ckpts")
	venv := filepath.Join(dir, "venv", "bin")
	if err := os.MkdirAll(filepath.Join(repo, "models", "minimax_h3"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(ckpt, "Qwen3-VL-32B-Instruct"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(venv, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "python3"), []byte("#!/bin/true\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{
		"MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors",
		"minimax_h3_video_vae_fp8mix.safetensors",
		"MiniMax-H3-audio_vae_fp32.safetensors",
	} {
		if err := os.WriteFile(filepath.Join(ckpt, name), []byte(strings.Repeat("x", 2048)), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(ckpt, "Qwen3-VL-32B-Instruct", "qwen3vl-32B-MiniMax-H3-Q2_K.gguf"), []byte(strings.Repeat("x", 2048)), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendH3},
		BackendPaths: map[string]string{
			"wan2gp_repo":     repo,
			"wan2gp_ckpt_dir": ckpt,
			"wan2gp_venv":     filepath.Join(dir, "venv"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Runner:  h3RunnerWan2GP,
			Profile: h3ProfileFL2VAPruned,
		},
	}
	payload, err := buildVideoJobPayload(model.BackendH3, cfg, *cfg.VideoGeneration, "minimax-h3-fl2va-pruned:lab", "a fox", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["H3_MODEL_TYPE"] != "minimax_h3_fl2va_pruned" {
		t.Fatalf("model_type: %s", payload.Env["H3_MODEL_TYPE"])
	}
}

func TestWanInstallProfileAnimate(t *testing.T) {
	if got := wanInstallProfile(wanProfile22Animate14B); got != "animate" {
		t.Fatalf("wanInstallProfile: got %q want animate", got)
	}
	if got := defaultWanTimeout(wanProfile22Animate14B); got != wanAnimateTimeoutSec {
		t.Fatalf("defaultWanTimeout: got %d want %d", got, wanAnimateTimeoutSec)
	}
}

func TestIsWanAnimateProfileDoesNotMatchAnimate2(t *testing.T) {
	if isWanAnimateProfile(wanProfile22Animate2_14B) {
		t.Fatal("wan2.2-animate-2-14b must not classify as Animate-14B")
	}
	if !isWanAnimate2Profile(wanProfile22Animate2_14B) {
		t.Fatal("expected isWanAnimate2Profile")
	}
	if isWanAnimate2Profile(wanProfile22Animate14B) {
		t.Fatal("Animate-14B must not classify as Animate-2")
	}
	if !isWanAnimateFamilyProfile(wanProfile22Animate14B) || !isWanAnimateFamilyProfile(wanProfile22Animate2_14B) {
		t.Fatal("both animate tags belong to the family")
	}
	if got := wanInstallProfile(wanProfile22Animate2_14B); got != "animate2" {
		t.Fatalf("wanInstallProfile: got %q want animate2", got)
	}
	if got := defaultWanTimeout(wanProfile22Animate2_14B); got != wanAnimate2TimeoutSec {
		t.Fatalf("defaultWanTimeout: got %d want %d", got, wanAnimate2TimeoutSec)
	}
}

func TestIsWanAnimate2MLXProfile(t *testing.T) {
	if !isWanAnimate2MLXProfile(wanProfile22Animate2MLX) {
		t.Fatal("expected isWanAnimate2MLXProfile")
	}
	if isWanAnimate2Profile(wanProfile22Animate2MLX) {
		t.Fatal("Animate-2 MLX must not classify as CUDA Animate-2")
	}
	if !isWanAnimateFamilyProfile(wanProfile22Animate2MLX) {
		t.Fatal("Animate-2 MLX belongs to the animate media family")
	}
	if got := wanInstallProfile(wanProfile22Animate2MLX); got != "animate2-mlx" {
		t.Fatalf("wanInstallProfile: got %q", got)
	}
	if got := defaultWanTimeout(wanProfile22Animate2MLX); got != wanAnimate2MLXTimeoutSec {
		t.Fatalf("defaultWanTimeout: got %d", got)
	}

	cfg := model.VideoGenerationConfig{Profile: wanProfile22Animate2MLX, Frames: 17, Size: "512x288"}
	err := validateWanAnimate2MLXPlan(cfg, nil)
	if runtime.GOOS != "darwin" {
		if err == nil {
			t.Fatal("expected Linux 400 for Animate-2 MLX")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	prev := wanAnimate2MLXPlatformErr
	wanAnimate2MLXPlatformErr = func() error { return nil }
	t.Cleanup(func() { wanAnimate2MLXPlatformErr = prev })
	if err := validateWanAnimate2MLXPlan(cfg, map[string]any{"animate_mode": "animation"}); err == nil {
		t.Fatal("expected animate_mode reject")
	}
	big := model.VideoGenerationConfig{Profile: wanProfile22Animate2MLX, Frames: 17, Size: "1280x720"}
	if err := validateWanAnimate2MLXPlan(big, nil); err == nil {
		t.Fatal("expected 720p area reject")
	}
	ok := model.VideoGenerationConfig{Profile: wanProfile22Animate2MLX, Frames: 17, Size: "480x832"}
	if err := validateWanAnimate2MLXPlan(ok, nil); err != nil {
		t.Fatal(err)
	}

	// CUDA Animate-2 still Darwin-400
	cudaErr := validateWanAnimate2Plan(model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B}, nil)
	if runtime.GOOS == "darwin" && cudaErr == nil {
		t.Fatal("expected Darwin 400 for CUDA Animate-2")
	}
}

func TestBuildWanAnimate2MLXPayloadContract(t *testing.T) {
	prev := wanAnimate2MLXPlatformErr
	wanAnimate2MLXPlatformErr = func() error { return nil }
	t.Cleanup(func() { wanAnimate2MLXPlatformErr = prev })

	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)

	base := t.TempDir()
	mlxDir := filepath.Join(base, "animate2-mlx")
	if err := os.MkdirAll(filepath.Join(mlxDir, "mlx"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mlxDir, "mlx", "animate2_dit.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	venv := filepath.Join(base, "venv")
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, "001.mp4"), []byte("vid"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_animate2_mlx_dir":  mlxDir,
			"wan_animate2_mlx_venv": venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile22Animate2MLX,
			VRAMTier:   "uma",
			Frames:     37,
			Steps:      10,
			TimeoutSec: 7200,
			// Size empty → auto-fit
		},
	}
	opts := map[string]any{
		"reference_image": "character",
		"driving_video":   "motion",
		"max_seconds":     3,
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-animate-2-mlx", "a kitten", nil, time.Now().UTC(), staging, opts)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_FPS"] != "16" {
		t.Fatalf("WAN_FPS=%q want 16 (CUDA helper must not leave 24)", payload.Env["WAN_FPS"])
	}
	if payload.Env["WAN_SAMPLE_GUIDE_SCALE"] != "1.0" {
		t.Fatalf("guide=%q want 1.0", payload.Env["WAN_SAMPLE_GUIDE_SCALE"])
	}
	if payload.Env["WAN_CLIP_LEN"] != "37" || payload.Env["WAN_FRAMES"] != "37" {
		t.Fatalf("clip_len frames=%q clip=%q", payload.Env["WAN_FRAMES"], payload.Env["WAN_CLIP_LEN"])
	}
	if payload.Env["WAN_MAX_SECONDS"] != "3" {
		t.Fatalf("WAN_MAX_SECONDS=%q want 3", payload.Env["WAN_MAX_SECONDS"])
	}
	if payload.Env["WAN_WIDTH"] != "0" || payload.Env["WAN_HEIGHT"] != "0" {
		t.Fatalf("auto-fit canvas should be 0x0, got %sx%s", payload.Env["WAN_WIDTH"], payload.Env["WAN_HEIGHT"])
	}
	if !strings.HasSuffix(payload.Env["WAN_REFER_IMAGE"], "000.png") {
		t.Fatalf("WAN_REFER_IMAGE: %q", payload.Env["WAN_REFER_IMAGE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_DRIVING_VIDEO"], "001.mp4") {
		t.Fatalf("WAN_DRIVING_VIDEO: %q", payload.Env["WAN_DRIVING_VIDEO"])
	}
}

func TestValidateWanAnimatePlan(t *testing.T) {
	cfg := model.VideoGenerationConfig{Profile: wanProfile22Animate14B, Frames: 77}
	opts := map[string]any{
		"reference_image": "character",
		"driving_video":   "motion",
		"animate_mode":    "animation",
		"refert_num":      1,
		"max_seconds":     5,
	}
	badFrames := cfg
	badFrames.Frames = 80
	if err := validateWanAnimatePlan(badFrames, opts); err == nil {
		t.Fatal("expected 4n+1 frames reject")
	}
	badRefert := map[string]any{}
	for k, v := range opts {
		badRefert[k] = v
	}
	badRefert["refert_num"] = 77
	if err := validateWanAnimatePlan(cfg, badRefert); err == nil {
		t.Fatal("expected refert_num reject")
	}
	badMax := map[string]any{}
	for k, v := range opts {
		badMax[k] = v
	}
	badMax["max_seconds"] = 20
	if err := validateWanAnimatePlan(cfg, badMax); err == nil {
		t.Fatal("expected max_seconds reject")
	}
	withKF := map[string]any{}
	for k, v := range opts {
		withKF[k] = v
	}
	withKF["keyframes"] = []any{"a"}
	if err := validateWanAnimatePlan(cfg, withKF); err == nil {
		t.Fatal("expected keyframes reject")
	}
	badMode := map[string]any{}
	for k, v := range opts {
		badMode[k] = v
	}
	badMode["animate_mode"] = "morph"
	if err := validateWanAnimatePlan(cfg, badMode); err == nil {
		t.Fatal("expected animate_mode reject")
	}
	err := validateWanAnimatePlan(cfg, opts)
	if runtime.GOOS == "darwin" {
		if err == nil {
			t.Fatal("expected Darwin reject")
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
}

func TestBuildWanAnimatePayload(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP", "")
	t.Setenv("ZEROLLAMA_WAN_UNLOAD_T5", "")
	t.Setenv("ZEROLLAMA_WAN_VAE_CPU", "")

	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, "001.mp4"), []byte("vid"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_repo":     filepath.Join(t.TempDir(), "Wan2.2"),
			"wan_ckpt_dir": filepath.Join(t.TempDir(), "ckpt"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:      wanProfile22Animate14B,
			VRAMTier:     "24g",
			Size:         "1280x720",
			Frames:       77,
			Steps:        20,
			TimeoutSec:   7200,
			T5CPU:        true,
			OffloadModel: true,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_ckpt_dir"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_ckpt_dir"], "dummy.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	wantVenv := filepath.Join(filepath.Dir(cfg.BackendPaths["wan_repo"]), "venv")
	if err := os.MkdirAll(filepath.Join(wantVenv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wantVenv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	opts := map[string]any{
		"animate_mode": "replacement",
		"refert_num":   5,
		"fps":          24,
		"max_seconds":  4,
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-animate-14b", "note", nil, time.Now().UTC(), staging, opts)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_VAE_CPU"] != "0" {
		t.Fatalf("WAN_VAE_CPU: %q", payload.Env["WAN_VAE_CPU"])
	}
	if payload.Env["WAN_UNLOAD_T5"] != "1" {
		t.Fatalf("WAN_UNLOAD_T5: %q", payload.Env["WAN_UNLOAD_T5"])
	}
	if payload.Env["WAN_MMGP"] != "0" {
		t.Fatalf("WAN_MMGP: %q", payload.Env["WAN_MMGP"])
	}
	if payload.Env["WAN_ANIMATE_MODE"] != "replacement" {
		t.Fatalf("WAN_ANIMATE_MODE: %q", payload.Env["WAN_ANIMATE_MODE"])
	}
	if payload.Env["WAN_REFERT_NUM"] != "5" {
		t.Fatalf("WAN_REFERT_NUM: %q", payload.Env["WAN_REFERT_NUM"])
	}
	if payload.Env["WAN_FPS"] != "24" {
		t.Fatalf("WAN_FPS: %q", payload.Env["WAN_FPS"])
	}
	if payload.Env["WAN_MAX_SECONDS"] != "4" {
		t.Fatalf("WAN_MAX_SECONDS: %q", payload.Env["WAN_MAX_SECONDS"])
	}
	if !strings.HasSuffix(payload.Env["WAN_REFER_IMAGE"], "000.png") {
		t.Fatalf("WAN_REFER_IMAGE: %q", payload.Env["WAN_REFER_IMAGE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_DRIVING_VIDEO"], "001.mp4") {
		t.Fatalf("WAN_DRIVING_VIDEO: %q", payload.Env["WAN_DRIVING_VIDEO"])
	}
	if payload.Env["WAN_CONVERT_MODEL_DTYPE"] != "true" {
		t.Fatalf("WAN_CONVERT_MODEL_DTYPE: %q", payload.Env["WAN_CONVERT_MODEL_DTYPE"])
	}
}

func TestValidateWanAnimate2Plan(t *testing.T) {
	prev := wanAnimate2GPUInventory
	t.Cleanup(func() { wanAnimate2GPUInventory = prev })

	cfg := model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B, Size: "720x1280", Frames: 81}
	opts := map[string]any{
		"reference_image": "character",
		"driving_video":   "motion",
		"max_seconds":     5,
	}

	wanAnimate2GPUInventory = func() (int, uint64) { return 8, 80 << 30 }
	err := validateWanAnimate2Plan(cfg, opts)
	if runtime.GOOS == "darwin" {
		if err == nil {
			t.Fatal("expected Darwin reject")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	withMode := map[string]any{}
	for k, v := range opts {
		withMode[k] = v
	}
	withMode["animate_mode"] = "animation"
	wanAnimate2GPUInventory = func() (int, uint64) { return 8, 80 << 30 }
	if err := validateWanAnimate2Plan(cfg, withMode); err == nil {
		t.Fatal("expected animate_mode reject")
	}
}

func TestWanAnimate2SizeOK(t *testing.T) {
	// Pure helper — covers recipes without Darwin short-circuit.
	if err := wanAnimate2SizeOK(1, 832, 480); err == nil {
		t.Fatal("expected 1-GPU reject")
	}
	if err := wanAnimate2SizeOK(2, 720, 1280); err == nil {
		t.Fatal("expected 720p reject on 2 GPUs")
	}
	if err := wanAnimate2SizeOK(2, 832, 480); err != nil {
		t.Fatalf("832x480 on 2 GPUs should pass: %v", err)
	}
	if err := wanAnimate2SizeOK(8, 720, 1280); err != nil {
		t.Fatalf("720p on 8 GPUs should pass: %v", err)
	}
}

func TestAdmitWanAnimate2GPURejectsSmallVRAM(t *testing.T) {
	prev := wanAnimate2GPUInventory
	t.Cleanup(func() { wanAnimate2GPUInventory = prev })
	wanAnimate2GPUInventory = func() (int, uint64) { return 1, 24 << 30 }
	err := admitWanAnimate2GPU(model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B})
	if err == nil {
		t.Fatal("expected 24 GiB reject")
	}
	// 79 GiB should pass (1 GiB slack for discovery under-report of A800).
	wanAnimate2GPUInventory = func() (int, uint64) { return 8, 79 << 30 }
	if err := admitWanAnimate2GPU(model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B}); err != nil {
		t.Fatal(err)
	}
	wanAnimate2GPUInventory = func() (int, uint64) { return 8, 80 << 30 }
	if err := admitWanAnimate2GPU(model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B}); err != nil {
		t.Fatal(err)
	}
}

func TestAdmitWanAnimate2HostRAM(t *testing.T) {
	prevMem := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prevMem })
	cfg := model.VideoGenerationConfig{Profile: wanProfile22Animate2_14B}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 50 << 30}, nil
	}
	if err := admitWanAnimate2HostRAM(cfg); err != nil {
		t.Fatalf("128 total / 50 free should pass: %v", err)
	}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 30 << 30}, nil
	}
	if err := admitWanAnimate2HostRAM(cfg); err == nil {
		t.Fatal("expected free <40 GiB reject")
	}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 48 << 30, FreeMemory: 40 << 30}, nil
	}
	if err := admitWanAnimate2HostRAM(cfg); err == nil {
		t.Fatal("expected total <64 GiB reject")
	}
}

func TestWanCkptLooksPopulatedNested(t *testing.T) {
	root := t.TempDir()
	if wanCkptLooksPopulated(root) {
		t.Fatal("empty dir should be false")
	}
	nested := filepath.Join(root, "wan_animate_2")
	if err := os.MkdirAll(nested, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(nested, "wan_animate_2_bf16.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if !wanCkptLooksPopulated(root) {
		t.Fatal("nested safetensors should count as populated")
	}
}

func TestIsWanDancerProfileDoesNotMatchAnimate(t *testing.T) {
	if isWanAnimateProfile(wanProfileDancer14B) || isWanAnimate2Profile(wanProfileDancer14B) {
		t.Fatal("wan-dancer-14b must not classify as Animate")
	}
	if isWanAnimateFamilyProfile(wanProfileDancer14B) {
		t.Fatal("dancer is not in the animate media family")
	}
	if !isWanDancerProfile(wanProfileDancer14B) {
		t.Fatal("expected isWanDancerProfile")
	}
	if got := wanInstallProfile(wanProfileDancer14B); got != "dancer" {
		t.Fatalf("wanInstallProfile: got %q want dancer", got)
	}
	if got := defaultWanTimeout(wanProfileDancer14B); got != wanDancerTimeoutSec {
		t.Fatalf("defaultWanTimeout: got %d want %d", got, wanDancerTimeoutSec)
	}
}

func TestValidateWanDancerPlan(t *testing.T) {
	prev := wanDancerGPUInventory
	t.Cleanup(func() { wanDancerGPUInventory = prev })

	cfg := model.VideoGenerationConfig{Profile: wanProfileDancer14B, Size: "720x1280", Frames: 149, Steps: 48}
	opts := map[string]any{
		"reference_image": "character",
		"music":           "track",
		"max_seconds":     60,
	}

	wanDancerGPUInventory = func() (int, uint64) { return 8, 80 << 30 }
	err := validateWanDancerPlan(cfg, opts)
	if runtime.GOOS == "darwin" {
		if err == nil {
			t.Fatal("expected Darwin reject")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	wanDancerGPUInventory = func() (int, uint64) { return 4, 80 << 30 }
	if runtime.GOOS != "darwin" {
		if err := validateWanDancerPlan(cfg, opts); err == nil {
			t.Fatal("expected not-8 GPU reject (400)")
		}
	}

	withMode := map[string]any{}
	for k, v := range opts {
		withMode[k] = v
	}
	withMode["animate_mode"] = "animation"
	wanDancerGPUInventory = func() (int, uint64) { return 8, 80 << 30 }
	if err := validateWanDancerPlan(cfg, withMode); err == nil {
		t.Fatal("expected animate_mode reject")
	}

	badMax := map[string]any{}
	for k, v := range opts {
		badMax[k] = v
	}
	badMax["max_seconds"] = 120
	if err := validateWanDancerPlan(cfg, badMax); err == nil {
		t.Fatal("expected max_seconds reject")
	}
}

func TestAdmitWanDancerGPURejectsSmallVRAM(t *testing.T) {
	prev := wanDancerGPUInventory
	t.Cleanup(func() { wanDancerGPUInventory = prev })
	wanDancerGPUInventory = func() (int, uint64) { return 8, 24 << 30 }
	err := admitWanDancerGPU(model.VideoGenerationConfig{Profile: wanProfileDancer14B})
	if err == nil {
		t.Fatal("expected 24 GiB reject (503)")
	}
	wanDancerGPUInventory = func() (int, uint64) { return 8, 79 << 30 }
	if err := admitWanDancerGPU(model.VideoGenerationConfig{Profile: wanProfileDancer14B}); err != nil {
		t.Fatal(err)
	}
}

func TestAdmitWanDancerHostRAM(t *testing.T) {
	prevMem := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prevMem })
	cfg := model.VideoGenerationConfig{Profile: wanProfileDancer14B}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 512 << 30, FreeMemory: 448 << 30}, nil
	}
	if err := admitWanDancerHostRAM(cfg); err != nil {
		t.Fatalf("512/448 should pass: %v", err)
	}

	// A "512 GiB" box often reports a few GiB under 512×2³⁰ — 2 GiB slack must pass.
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: (512 << 30) - (1 << 30), FreeMemory: 448 << 30}, nil
	}
	if err := admitWanDancerHostRAM(cfg); err != nil {
		t.Fatalf("511 GiB total should pass with slack: %v", err)
	}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 512 << 30, FreeMemory: 400 << 30}, nil
	}
	if err := admitWanDancerHostRAM(cfg); err == nil {
		t.Fatal("expected free <448 GiB reject")
	}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 448 << 30}, nil
	}
	if err := admitWanDancerHostRAM(cfg); err == nil {
		t.Fatal("expected total <512 GiB reject")
	}
}

func TestBuildWanDancerPayload(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP", "")
	t.Setenv("ZEROLLAMA_WAN_UNLOAD_T5", "")
	t.Setenv("ZEROLLAMA_WAN_VAE_CPU", "")
	t.Setenv("ZEROLLAMA_WAN_FORCE_SDPA", "")

	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, "001.wav"), []byte("aud"), 0o644); err != nil {
		t.Fatal(err)
	}

	base := t.TempDir()
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_dancer_repo": filepath.Join(base, "Wan-Dancer"),
			"wan_dancer_ckpt": filepath.Join(base, "Wan-Dancer-14B"),
			"wan_dancer_venv": filepath.Join(base, "venv-dancer"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfileDancer14B,
			VRAMTier:   "32g",
			Size:       "720x1280",
			Frames:     149,
			Steps:      48,
			TimeoutSec: 14400,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_dancer_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_dancer_ckpt"], 0o755); err != nil {
		t.Fatal(err)
	}
	// Snapshot-root safetensors still count as populated.
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_dancer_ckpt"], "global_model.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	venv := cfg.BackendPaths["wan_dancer_venv"]
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	opts := map[string]any{
		"max_seconds": 60,
		"dance_style": "kpop",
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan-dancer-14b", "a dancer in red", nil, time.Now().UTC(), staging, opts)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_PROMPT"] != "a dancer in red" {
		t.Fatalf("WAN_PROMPT: %q", payload.Env["WAN_PROMPT"])
	}
	if payload.Env["WAN_VENV"] != venv {
		t.Fatalf("WAN_VENV: %q want %q", payload.Env["WAN_VENV"], venv)
	}
	if payload.Env["WAN_DANCER_GLOBAL_STEPS"] != "48" || payload.Env["WAN_DANCER_LOCAL_STEPS"] != "24" {
		t.Fatalf("steps: global=%q local=%q", payload.Env["WAN_DANCER_GLOBAL_STEPS"], payload.Env["WAN_DANCER_LOCAL_STEPS"])
	}
	if payload.Env["WAN_CFG_SCALE"] != "5" {
		t.Fatalf("WAN_CFG_SCALE: %q", payload.Env["WAN_CFG_SCALE"])
	}
	if payload.Env["WAN_MAX_SECONDS"] != "60" {
		t.Fatalf("WAN_MAX_SECONDS: %q", payload.Env["WAN_MAX_SECONDS"])
	}
	if payload.Env["WAN_DANCE_STYLE"] != "kpop" {
		t.Fatalf("WAN_DANCE_STYLE: %q", payload.Env["WAN_DANCE_STYLE"])
	}
	if payload.Env["WAN_SEED"] != "0" {
		t.Fatalf("WAN_SEED default: %q", payload.Env["WAN_SEED"])
	}
	if payload.Env["WAN_FORCE_SDPA"] != "0" {
		t.Fatalf("WAN_FORCE_SDPA: %q", payload.Env["WAN_FORCE_SDPA"])
	}
	if _, ok := payload.Env["WAN_ANIMATE_MODE"]; ok {
		t.Fatal("WAN_ANIMATE_MODE must not be set for dancer")
	}
	if !strings.HasSuffix(payload.Env["WAN_REFER_IMAGE"], "000.png") {
		t.Fatalf("WAN_REFER_IMAGE: %q", payload.Env["WAN_REFER_IMAGE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_MUSIC"], "001.wav") {
		t.Fatalf("WAN_MUSIC: %q", payload.Env["WAN_MUSIC"])
	}
	if payload.Env["WAN_WIDTH"] != "720" || payload.Env["WAN_HEIGHT"] != "1280" {
		t.Fatalf("canvas env: %sx%s", payload.Env["WAN_WIDTH"], payload.Env["WAN_HEIGHT"])
	}
}

func TestBuildWanAnimate2Payload(t *testing.T) {
	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_MMGP", "")
	t.Setenv("ZEROLLAMA_WAN_UNLOAD_T5", "")
	t.Setenv("ZEROLLAMA_WAN_VAE_CPU", "")

	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(staging, "001.mp4"), []byte("vid"), 0o644); err != nil {
		t.Fatal(err)
	}

	base := t.TempDir()
	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_animate2_repo": filepath.Join(base, "Wan-Animate-2"),
			"wan_animate2_ckpt": filepath.Join(base, "Wan2.2-Animate-2-14B"),
			"wan_animate2_venv": filepath.Join(base, "venv-animate2"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile22Animate2_14B,
			VRAMTier:   "32g",
			Size:       "720x1280",
			Frames:     81,
			Steps:      40,
			TimeoutSec: 7200,
		},
	}
	if err := os.MkdirAll(cfg.BackendPaths["wan_animate2_repo"], 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(cfg.BackendPaths["wan_animate2_ckpt"], "wan_animate_2"), 0o755); err != nil {
		t.Fatal(err)
	}
	// Mirror HF layout: weights live under wan_animate_2/, not the snapshot root.
	if err := os.WriteFile(filepath.Join(cfg.BackendPaths["wan_animate2_ckpt"], "wan_animate_2", "wan_animate_2_bf16.safetensors"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	venv := cfg.BackendPaths["wan_animate2_venv"]
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	opts := map[string]any{
		"fps":         24,
		"max_seconds": 5,
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-animate-2-14b", "a woman in a red jacket standing outdoors", nil, time.Now().UTC(), staging, opts)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_PROMPT"] != "a woman in a red jacket standing outdoors" {
		t.Fatalf("WAN_PROMPT: %q", payload.Env["WAN_PROMPT"])
	}
	if payload.Env["WAN_VENV"] != venv {
		t.Fatalf("WAN_VENV: %q want %q", payload.Env["WAN_VENV"], venv)
	}
	if payload.Env["WAN_WIDTH"] != "720" || payload.Env["WAN_HEIGHT"] != "1280" {
		t.Fatalf("size env: %sx%s", payload.Env["WAN_WIDTH"], payload.Env["WAN_HEIGHT"])
	}
	if payload.Env["WAN_CLIP_LEN"] != "81" {
		t.Fatalf("WAN_CLIP_LEN: %q", payload.Env["WAN_CLIP_LEN"])
	}
	if payload.Env["WAN_FPS"] != "24" {
		t.Fatalf("WAN_FPS: %q", payload.Env["WAN_FPS"])
	}
	if payload.Env["WAN_SAMPLE_GUIDE_SCALE"] != "3" && payload.Env["WAN_SAMPLE_GUIDE_SCALE"] != "3.0" {
		t.Fatalf("WAN_SAMPLE_GUIDE_SCALE: %q", payload.Env["WAN_SAMPLE_GUIDE_SCALE"])
	}
	if payload.Env["WAN_VAE_CPU"] != "0" || payload.Env["WAN_MMGP"] != "0" {
		t.Fatalf("VAE/MMGP: %q/%q", payload.Env["WAN_VAE_CPU"], payload.Env["WAN_MMGP"])
	}
	if _, ok := payload.Env["WAN_ANIMATE_MODE"]; ok {
		t.Fatal("WAN_ANIMATE_MODE must not be set for Animate-2")
	}
	if payload.Env["WAN_CONVERT_MODEL_DTYPE"] != "" {
		t.Fatalf("WAN_CONVERT_MODEL_DTYPE should be unset for Animate-2, got %q", payload.Env["WAN_CONVERT_MODEL_DTYPE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_REFER_IMAGE"], "000.png") {
		t.Fatalf("WAN_REFER_IMAGE: %q", payload.Env["WAN_REFER_IMAGE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_DRIVING_VIDEO"], "001.mp4") {
		t.Fatalf("WAN_DRIVING_VIDEO: %q", payload.Env["WAN_DRIVING_VIDEO"])
	}
}

func TestIsWanA14BProfiles(t *testing.T) {
	if !isWanA14BT2VCudaProfile(wanProfile22T2VA14B) || !isWanA14BI2VProfile(wanProfile22I2VA14B) {
		t.Fatal("expected CUDA A14B profiles")
	}
	if !isWanA14BMLXProfile(wanProfile22T2VA14BMLX) {
		t.Fatal("expected MLX A14B profile")
	}
	if isWanA14BCudaProfile(wanProfile22T2VA14BMLX) || isWanA14BMLXProfile(wanProfile22T2VA14B) {
		t.Fatal("CUDA and MLX A14B tags must not cross-match")
	}
	if isWanAnimateProfile(wanProfile22T2VA14B) || isWanDancerProfile(wanProfile22T2VA14B) {
		t.Fatal("A14B must not classify as Animate/Dancer")
	}
	if got := wanInstallProfile(wanProfile22T2VA14B); got != "a14b" {
		t.Fatalf("wanInstallProfile cuda: got %q", got)
	}
	if got := wanInstallProfile(wanProfile22T2VA14BMLX); got != "a14b-mlx" {
		t.Fatalf("wanInstallProfile mlx: got %q", got)
	}
	if got := defaultWanTimeout(wanProfile22T2VA14BMLX); got != wanA14BMLXTimeoutSec {
		t.Fatalf("mlx timeout: %d", got)
	}
}

func TestValidateWanA14BCudaPlanPlatform(t *testing.T) {
	cfg := model.VideoGenerationConfig{Profile: wanProfile22T2VA14B, Frames: 81}
	err := validateWanA14BCudaPlan(cfg, nil, nil)
	if runtime.GOOS == "darwin" {
		if err == nil {
			t.Fatal("expected Darwin 400 for CUDA A14B")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	prevPlat := wanA14BCudaPlatformErr
	wanA14BCudaPlatformErr = func() error { return nil }
	t.Cleanup(func() { wanA14BCudaPlatformErr = prevPlat })

	i2v := model.VideoGenerationConfig{Profile: wanProfile22I2VA14B, Frames: 81}
	if err := validateWanA14BCudaPlan(i2v, nil, nil); err == nil {
		t.Fatal("expected I2V to require image/keyframe")
	}
	opts := map[string]any{"reference_image": "sess/still"}
	if err := validateWanA14BCudaPlan(i2v, opts, nil); err != nil {
		t.Fatal(err)
	}

	big := model.VideoGenerationConfig{Profile: wanProfile22T2VA14B, Frames: 81, Size: "1280x720"}
	if err := validateWanA14BCudaPlan(big, nil, nil); err == nil {
		t.Fatal("expected 720p reject")
	}
	okPortrait := model.VideoGenerationConfig{Profile: wanProfile22T2VA14B, Frames: 81, Size: "480x832"}
	if err := validateWanA14BCudaPlan(okPortrait, nil, nil); err != nil {
		t.Fatal(err)
	}
}

func TestValidateWanA14BMLXPlanPlatform(t *testing.T) {
	cfg := model.VideoGenerationConfig{Profile: wanProfile22T2VA14BMLX, Frames: 81}
	err := validateWanA14BMLXPlan(cfg, nil)
	if runtime.GOOS != "darwin" {
		if err == nil {
			t.Fatal("expected Linux 400 for MLX A14B")
		}
	} else if err != nil {
		t.Fatal(err)
	}
	if err := validateWanA14BMLXPlan(cfg, []string{"k1"}); err == nil {
		t.Fatal("expected keyframe reject on MLX T2V")
	}
}

func TestAdmitWanA14BGPURejectsSmallVRAM(t *testing.T) {
	prev := wanA14BGPUInventory
	t.Cleanup(func() { wanA14BGPUInventory = prev })
	wanA14BGPUInventory = func() (int, uint64) { return 1, 12 << 30 }
	if err := admitWanA14BGPU(model.VideoGenerationConfig{Profile: wanProfile22T2VA14B}); err == nil {
		t.Fatal("expected <14 GiB reject (503)")
	}
	wanA14BGPUInventory = func() (int, uint64) { return 1, 16 << 30 }
	if err := admitWanA14BGPU(model.VideoGenerationConfig{Profile: wanProfile22T2VA14B}); err != nil {
		t.Fatal(err)
	}
}

func TestAdmitWanA14BHostRAM(t *testing.T) {
	prev := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prev })
	cfg := model.VideoGenerationConfig{Profile: wanProfile22T2VA14B}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 40 << 30, FreeMemory: 28 << 30}, nil
	}
	if err := admitWanA14BHostRAM(cfg); err != nil {
		t.Fatalf("40/28 should pass: %v", err)
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 32 << 30, FreeMemory: 28 << 30}, nil
	}
	if err := admitWanA14BHostRAM(cfg); err == nil {
		t.Fatal("expected total <40 GiB reject")
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 40 << 30, FreeMemory: 20 << 30}, nil
	}
	if err := admitWanA14BHostRAM(cfg); err == nil {
		t.Fatal("expected free <28 GiB reject")
	}
}

func TestAdmitWanA14BMLXHostRAM(t *testing.T) {
	prev := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prev })
	cfg := model.VideoGenerationConfig{Profile: wanProfile22T2VA14BMLX}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 80 << 30}, nil
	}
	if err := admitWanA14BMLXHostRAM(cfg); err != nil {
		t.Fatalf("128 GiB should pass: %v", err)
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 64 << 30, FreeMemory: 50 << 30}, nil
	}
	if err := admitWanA14BMLXHostRAM(cfg); err == nil {
		t.Fatal("expected <96 GiB UMA reject (503)")
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 32 << 30}, nil
	}
	if err := admitWanA14BMLXHostRAM(cfg); err == nil {
		t.Fatal("expected free <48 GiB reject (503)")
	}
}

func TestBuildWanA14BCudaPayload(t *testing.T) {
	prevPlat := wanA14BCudaPlatformErr
	wanA14BCudaPlatformErr = func() error { return nil }
	t.Cleanup(func() { wanA14BCudaPlatformErr = prevPlat })

	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)
	t.Setenv("ZEROLLAMA_VIDEO_CLI", "")
	t.Setenv("ZEROLLAMA_WAN_CLI", "")

	base := t.TempDir()
	ckpt := filepath.Join(base, "Wan2.2-A14B-GGUF")
	for _, sub := range []string{
		"t2v/high_noise_model", "t2v/low_noise_model",
		"i2v/high_noise_model", "i2v/low_noise_model",
	} {
		if err := os.MkdirAll(filepath.Join(ckpt, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	write := func(rel string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(ckpt, rel), []byte("gguf"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	write("t2v/high_noise_model/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf")
	write("t2v/low_noise_model/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf")
	write("i2v/high_noise_model/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf")
	write("i2v/low_noise_model/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf")
	write("umt5-xxl-encoder-Q4_K_M.gguf")
	write("Wan2.1_VAE.safetensors")

	venv := filepath.Join(base, "venv-a14b")
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_a14b_ckpt": ckpt,
			"wan_a14b_venv": venv,
			"wan_a14b_t5":   filepath.Join(ckpt, "umt5-xxl-encoder-Q4_K_M.gguf"),
			"wan_a14b_vae":  filepath.Join(ckpt, "Wan2.1_VAE.safetensors"),
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile22T2VA14B,
			VRAMTier:   "16g",
			Size:       "480x832",
			Frames:     81,
			Steps:      40,
			TimeoutSec: 7200,
		},
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-t2v-a14b", "a horse runs", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(strings.ToLower(payload.Env["WAN_A14B_HIGH_NOISE"]), "high_noise") {
		t.Fatalf("high noise path: %q", payload.Env["WAN_A14B_HIGH_NOISE"])
	}
	if !strings.Contains(strings.ToLower(payload.Env["WAN_A14B_LOW_NOISE"]), "low_noise") {
		t.Fatalf("low noise path: %q", payload.Env["WAN_A14B_LOW_NOISE"])
	}
	if !strings.HasSuffix(payload.Env["WAN_A14B_T5"], "Q4_K_M.gguf") {
		t.Fatalf("T5: %q", payload.Env["WAN_A14B_T5"])
	}
	if !strings.Contains(payload.Env["WAN_A14B_VAE"], "Wan2.1_VAE") {
		t.Fatalf("VAE: %q", payload.Env["WAN_A14B_VAE"])
	}
	if payload.Env["WAN_SIZE"] != "480x832" || payload.Env["WAN_FRAMES"] != "81" {
		t.Fatalf("canvas: size=%q frames=%q", payload.Env["WAN_SIZE"], payload.Env["WAN_FRAMES"])
	}
	if payload.Env["WAN_A14B_VARIANT"] != "t2v" {
		t.Fatalf("variant: %q", payload.Env["WAN_A14B_VARIANT"])
	}
	if payload.Env["WAN_FORCE_SDPA"] != "1" {
		t.Fatalf("WAN_FORCE_SDPA: %q want 1 (SM120-safe)", payload.Env["WAN_FORCE_SDPA"])
	}
	if _, ok := payload.Env["WAN_A14B_CLIP"]; ok {
		t.Fatal("CLIP path must not be set for I2V/T2V A14B")
	}

	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg.VideoGeneration.Profile = wanProfile22I2VA14B
	payload, err = buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-i2v-a14b", "cat on beach", nil, time.Now().UTC(), staging, nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_A14B_VARIANT"] != "i2v" {
		t.Fatalf("i2v variant: %q", payload.Env["WAN_A14B_VARIANT"])
	}
	if payload.Env["WAN_A14B_INPUT_IMAGE"] == "" {
		t.Fatal("expected WAN_A14B_INPUT_IMAGE")
	}
	if !strings.Contains(strings.ToLower(payload.Env["WAN_A14B_HIGH_NOISE"]), "i2v") {
		t.Fatalf("i2v high noise should be under i2v/: %q", payload.Env["WAN_A14B_HIGH_NOISE"])
	}
}

func TestBuildWanA14BMLXPayload(t *testing.T) {
	prevPlat := wanA14BMLXPlatformErr
	wanA14BMLXPlatformErr = func() error { return nil }
	t.Cleanup(func() { wanA14BMLXPlatformErr = prevPlat })

	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)

	base := t.TempDir()
	pack := filepath.Join(base, "Wan2.2-T2V-A14B-MLX")
	if err := os.MkdirAll(filepath.Join(pack, "bf16"), 0o755); err != nil {
		t.Fatal(err)
	}
	venv := filepath.Join(base, "venv-a14b-mlx")
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "pocketai-wan-video"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendWan},
		BackendPaths: map[string]string{
			"wan_a14b_mlx_dir":  pack,
			"wan_a14b_mlx_venv": venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    wanProfile22T2VA14BMLX,
			VRAMTier:   "uma",
			Size:       "832x480",
			Frames:     81,
			Steps:      40,
			TimeoutSec: 14400,
		},
	}
	payload, err := buildWanVideoPayload(cfg, *cfg.VideoGeneration, "wan2.2-t2v-a14b-mlx", "a horse runs", nil, time.Now().UTC(), "", nil)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["WAN_A14B_MLX_MODEL"] != "bf16" {
		t.Fatalf("precision: %q", payload.Env["WAN_A14B_MLX_MODEL"])
	}
	if payload.Env["WAN_SIZE"] != "832x480" {
		t.Fatalf("size: %q", payload.Env["WAN_SIZE"])
	}
	if payload.Env["WAN_A14B_HIGH_NOISE"] != "" || payload.Env["WAN_A14B_T5"] != "" {
		t.Fatal("MLX payload must not set GGUF paths")
	}
	if payload.Env["WAN_VENV"] != venv {
		t.Fatalf("venv: %q", payload.Env["WAN_VENV"])
	}
}
