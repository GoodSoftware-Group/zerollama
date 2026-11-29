package server

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/types/model"
)

func TestResolveHunyuanMLXDoesNotBorrowLTXOrWanDefaults(t *testing.T) {
	m := &Model{Config: model.ConfigV2{
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:  hunyuanProfile15T2VMLX,
			VRAMTier: "16g",
		},
	}}
	cfg, err := resolveVideoGenerationConfig(m, openai.VideoCreateRequest{Model: "hunyuanvideo-1.5-t2v-mlx", Prompt: "a horse"})
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Frames != hunyuan15MLXDefaultFrames || cfg.Steps != hunyuan15MLXDefaultSteps || cfg.Size != hunyuan15MLXDefaultSize {
		t.Fatalf("defaults: frames=%d steps=%d size=%s", cfg.Frames, cfg.Steps, cfg.Size)
	}
	if cfg.T5CPU || cfg.OffloadModel {
		t.Fatalf("hunyuan inherited Wan 16g T5/offload: t5=%v offload=%v", cfg.T5CPU, cfg.OffloadModel)
	}
	if isLtxMLXProfile(hunyuanProfile15T2VMLX) || isLtxMLXProfile(wanProfile22T2VA14BMLX) {
		t.Fatal("Wan/Hunyuan mlx tags must not classify as ltx-mlx")
	}
	for _, p := range []string{hunyuanProfile15T2V, hunyuanProfile15I2V, hunyuanProfile15T2VMLX, wanProfile22T2VA14B, wanProfile22I2VA14B, wanProfile22T2VA14BMLX} {
		if isWanDancerProfile(p) || isWanAnimate2Profile(p) || isWanTI2VProfile(p) || isH3Wan2GPProfile(p) || isH3Canvas768(p) {
			t.Fatalf("%s matched another video family", p)
		}
	}

	a14b := &Model{Config: model.ConfigV2{
		VideoGeneration: &model.VideoGenerationConfig{Profile: wanProfile22T2VA14BMLX, VRAMTier: "uma"},
	}}
	got, err := resolveVideoGenerationConfig(a14b, openai.VideoCreateRequest{Model: "wan2.2-t2v-a14b-mlx", Prompt: "a horse"})
	if err != nil {
		t.Fatal(err)
	}
	if got.Frames != wanA14BDefaultFrames || got.Steps != wanA14BDefaultSteps || got.Size != wanA14BMLXDefaultSize {
		t.Fatalf("a14b-mlx defaults: frames=%d steps=%d size=%s", got.Frames, got.Steps, got.Size)
	}
}

func TestIsHunyuan15Profiles(t *testing.T) {
	if !isHunyuan15T2VCudaProfile(hunyuanProfile15T2V) || !isHunyuan15I2VProfile(hunyuanProfile15I2V) {
		t.Fatal("expected CUDA Hunyuan 1.5 profiles")
	}
	if !isHunyuan15MLXProfile(hunyuanProfile15T2VMLX) {
		t.Fatal("expected MLX Hunyuan 1.5 profile")
	}
	if isHunyuan15CudaProfile(hunyuanProfile15T2VMLX) || isHunyuan15MLXProfile(hunyuanProfile15T2V) {
		t.Fatal("CUDA and MLX Hunyuan tags must not cross-match")
	}
	if isWanA14BProfile(hunyuanProfile15T2V) {
		t.Fatal("Hunyuan must not classify as Wan A14B")
	}
}

func TestVideoBackendErrAllowsHunyuan(t *testing.T) {
	if err := videoBackendErr(model.BackendHunyuan); err != nil {
		t.Fatal(err)
	}
}

func TestValidateHunyuan15CudaPlan(t *testing.T) {
	cfg := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 121}
	err := validateHunyuan15CudaPlan(cfg, nil, nil)
	if runtime.GOOS == "darwin" {
		if err == nil {
			t.Fatal("expected Darwin 400 for CUDA Hunyuan")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	prevPlat := hunyuan15CudaPlatformErr
	hunyuan15CudaPlatformErr = func() error { return nil }
	t.Cleanup(func() { hunyuan15CudaPlatformErr = prevPlat })

	i2v := model.VideoGenerationConfig{Profile: hunyuanProfile15I2V, Frames: 121}
	if err := validateHunyuan15CudaPlan(i2v, nil, nil); err == nil {
		t.Fatal("expected I2V to require image/keyframe")
	}
	opts := map[string]any{"reference_image": "sess/still"}
	if err := validateHunyuan15CudaPlan(i2v, opts, nil); err != nil {
		t.Fatal(err)
	}
	if err := validateHunyuan15CudaPlan(model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 121}, nil, []string{"k1"}); err == nil {
		t.Fatal("expected T2V keyframe reject")
	}

	big := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 121, Size: "1280x720"}
	if err := validateHunyuan15CudaPlan(big, nil, nil); err == nil {
		t.Fatal("expected 720p reject")
	}
	odd := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 121, Size: "640x480"}
	if err := validateHunyuan15CudaPlan(odd, nil, nil); err == nil {
		t.Fatal("expected non-bucket canvas reject")
	}
	okPortrait := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 121, Size: "480x832"}
	if err := validateHunyuan15CudaPlan(okPortrait, nil, nil); err != nil {
		t.Fatal(err)
	}
	badFrames := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V, Frames: 120}
	if err := validateHunyuan15CudaPlan(badFrames, nil, nil); err == nil {
		t.Fatal("expected non-4n+1 reject")
	}
}

func TestValidateHunyuan15MLXPlan(t *testing.T) {
	cfg := model.VideoGenerationConfig{Profile: hunyuanProfile15T2VMLX, Frames: 81}
	err := validateHunyuan15MLXPlan(cfg, nil)
	if runtime.GOOS != "darwin" {
		if err == nil {
			t.Fatal("expected Linux 400 for MLX Hunyuan")
		}
	} else if err != nil {
		t.Fatal(err)
	}

	prevPlat := hunyuan15MLXPlatformErr
	hunyuan15MLXPlatformErr = func() error { return nil }
	t.Cleanup(func() { hunyuan15MLXPlatformErr = prevPlat })

	if err := validateHunyuan15MLXPlan(cfg, []string{"k1"}); err == nil {
		t.Fatal("expected keyframe reject on MLX T2V")
	}
	under := model.VideoGenerationConfig{Profile: hunyuanProfile15T2VMLX, Frames: 81}
	if err := validateHunyuan15MLXPlan(under, nil); err != nil {
		t.Fatal(err)
	}
	big := model.VideoGenerationConfig{Profile: hunyuanProfile15T2VMLX, Frames: 81, Size: "1280x720"}
	if err := validateHunyuan15MLXPlan(big, nil); err == nil {
		t.Fatal("expected 720p reject on MLX")
	}
}

func TestAdmitHunyuan15GPURejectsSmallVRAM(t *testing.T) {
	prev := hunyuan15GPUInventory
	t.Cleanup(func() { hunyuan15GPUInventory = prev })
	hunyuan15GPUInventory = func() (int, uint64) { return 1, 12 << 30 }
	if err := admitHunyuan15GPU(model.VideoGenerationConfig{Profile: hunyuanProfile15T2V}); err == nil {
		t.Fatal("expected <14 GiB reject (503)")
	}
	hunyuan15GPUInventory = func() (int, uint64) { return 1, 16 << 30 }
	if err := admitHunyuan15GPU(model.VideoGenerationConfig{Profile: hunyuanProfile15T2V}); err != nil {
		t.Fatal(err)
	}
}

func TestAdmitHunyuan15CudaHostRAM(t *testing.T) {
	prev := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prev })
	cfg := model.VideoGenerationConfig{Profile: hunyuanProfile15T2V}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 64 << 30, FreeMemory: 40 << 30}, nil
	}
	if err := admitHunyuan15CudaHostRAM(cfg); err != nil {
		t.Fatalf("64/40 should pass: %v", err)
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 32 << 30, FreeMemory: 40 << 30}, nil
	}
	if err := admitHunyuan15CudaHostRAM(cfg); err == nil {
		t.Fatal("expected total <64 GiB reject")
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 64 << 30, FreeMemory: 30 << 30}, nil
	}
	if err := admitHunyuan15CudaHostRAM(cfg); err == nil {
		t.Fatal("expected free <40 GiB reject")
	}
}

func TestAdmitHunyuan15MLXHostRAM(t *testing.T) {
	prev := wanReadHostMem
	t.Cleanup(func() { wanReadHostMem = prev })
	cfg := model.VideoGenerationConfig{Profile: hunyuanProfile15T2VMLX}

	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 128 << 30, FreeMemory: 80 << 30}, nil
	}
	if err := admitHunyuan15MLXHostRAM(cfg); err != nil {
		t.Fatalf("128 GiB should pass: %v", err)
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 64 << 30, FreeMemory: 40 << 30}, nil
	}
	if err := admitHunyuan15MLXHostRAM(cfg); err != nil {
		t.Fatalf("64 GiB with enough free should pass: %v", err)
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 32 << 30, FreeMemory: 30 << 30}, nil
	}
	if err := admitHunyuan15MLXHostRAM(cfg); err == nil {
		t.Fatal("expected <48 GiB UMA reject (503)")
	}
	wanReadHostMem = func() (wanHostMem, error) {
		return wanHostMem{TotalMemory: 64 << 30, FreeMemory: 20 << 30}, nil
	}
	if err := admitHunyuan15MLXHostRAM(cfg); err == nil {
		t.Fatal("expected free <36 GiB reject (503)")
	}
}

func TestHunyuan15AspectRatio(t *testing.T) {
	// W:H (not 16:9) so generate.py's crop list snaps to 832×480, not 848×480.
	if got := hunyuan15AspectRatio(832, 480); got != "832:480" {
		t.Fatalf("landscape: %q", got)
	}
	if got := hunyuan15AspectRatio(480, 832); got != "480:832" {
		t.Fatalf("portrait: %q", got)
	}
}

func TestBuildHunyuan15CudaPayload(t *testing.T) {
	prevPlat := hunyuan15CudaPlatformErr
	hunyuan15CudaPlatformErr = func() error { return nil }
	t.Cleanup(func() { hunyuan15CudaPlatformErr = prevPlat })

	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)

	base := t.TempDir()
	repo := filepath.Join(base, "HunyuanVideo-1.5")
	ckpt := filepath.Join(repo, "ckpts")
	for _, sub := range []string{
		"transformer/480p_t2v_distilled",
		"transformer/480p_i2v_distilled",
		"vae",
		"text_encoder/llm",
		"text_encoder/Glyph-SDXL-v2",
		"text_encoder/byt5-small",
	} {
		if err := os.MkdirAll(filepath.Join(ckpt, filepath.FromSlash(sub)), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(repo, "generate.py"), []byte("# stub\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	venv := filepath.Join(base, "venv-hunyuan15")
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendHunyuan},
		BackendPaths: map[string]string{
			"hunyuan15_repo": repo,
			"hunyuan15_ckpt": ckpt,
			"hunyuan15_venv": venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    hunyuanProfile15T2V,
			VRAMTier:   "16g",
			Size:       "832x480",
			Frames:     121,
			Steps:      50,
			TimeoutSec: 7200,
		},
	}
	payload, err := buildHunyuanVideoPayload(cfg, *cfg.VideoGeneration, "hunyuanvideo-1.5-t2v", "a horse runs", nil, time.Now().UTC(), "")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasSuffix(payload.ScriptPath, "hunyuan_video_generate.py") {
		t.Fatalf("script: %q", payload.ScriptPath)
	}
	if payload.Env["HUNYUAN_CFG_DISTILLED"] != "true" {
		t.Fatalf("cfg_distilled: %q", payload.Env["HUNYUAN_CFG_DISTILLED"])
	}
	if payload.Env["HUNYUAN_RESOLUTION"] != "480p" {
		t.Fatalf("resolution: %q", payload.Env["HUNYUAN_RESOLUTION"])
	}
	if payload.Env["HUNYUAN_ASPECT_RATIO"] != "832:480" {
		t.Fatalf("aspect: %q", payload.Env["HUNYUAN_ASPECT_RATIO"])
	}
	if payload.Env["HUNYUAN_FRAMES"] != "121" || payload.Env["HUNYUAN_STEPS"] != "50" {
		t.Fatalf("frames/steps: %q/%q", payload.Env["HUNYUAN_FRAMES"], payload.Env["HUNYUAN_STEPS"])
	}
	if payload.Env["HUNYUAN_OFFLOADING"] != "true" || payload.Env["HUNYUAN_GROUP_OFFLOADING"] != "true" {
		t.Fatal("expected offloading + group_offloading")
	}
	if payload.Env["HUNYUAN_OVERLAP_GROUP_OFFLOADING"] != "false" {
		t.Fatal("expected overlap_group_offloading false")
	}
	if payload.Env["HUNYUAN_SR"] != "false" || payload.Env["HUNYUAN_REWRITE"] != "false" {
		t.Fatal("expected sr/rewrite false")
	}
	if payload.Env["HUNYUAN_SAVE_GENERATION_CONFIG"] != "false" {
		t.Fatal("expected save_generation_config false")
	}
	if payload.Env["HUNYUAN_USE_SAGEATTN"] != "false" || payload.Env["HUNYUAN_SPARSE_ATTN"] != "false" {
		t.Fatal("expected sage/sparse false")
	}
	if payload.Env["HUNYUAN_TRANSFORMER_DIR"] != hunyuan15DistilledT2VDir {
		t.Fatalf("transformer: %q", payload.Env["HUNYUAN_TRANSFORMER_DIR"])
	}
	if payload.Env["VIDEO_VRAM_NEED_MIB"] != "14000" {
		t.Fatalf("vram need: %q", payload.Env["VIDEO_VRAM_NEED_MIB"])
	}
	if payload.Env["HUNYUAN_VARIANT"] != "t2v" {
		t.Fatalf("variant: %q", payload.Env["HUNYUAN_VARIANT"])
	}

	// I2V without SigLIP → 400
	cfg.VideoGeneration.Profile = hunyuanProfile15I2V
	staging := t.TempDir()
	if err := os.WriteFile(filepath.Join(staging, "000.png"), []byte("img"), 0o644); err != nil {
		t.Fatal(err)
	}
	_, err = buildHunyuanVideoPayload(cfg, *cfg.VideoGeneration, "hunyuanvideo-1.5-i2v", "cat on beach", nil, time.Now().UTC(), staging)
	if err == nil || !strings.Contains(err.Error(), "FLUX.1-Redux") {
		t.Fatalf("expected SigLIP/FLUX hint, got %v", err)
	}

	// With SigLIP dir present, I2V payload builds.
	if err := os.MkdirAll(filepath.Join(ckpt, "vision_encoder", "siglip"), 0o755); err != nil {
		t.Fatal(err)
	}
	payload, err = buildHunyuanVideoPayload(cfg, *cfg.VideoGeneration, "hunyuanvideo-1.5-i2v", "cat on beach", nil, time.Now().UTC(), staging)
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["HUNYUAN_VARIANT"] != "i2v" {
		t.Fatalf("i2v variant: %q", payload.Env["HUNYUAN_VARIANT"])
	}
	if payload.Env["HUNYUAN_IMAGE"] == "" {
		t.Fatal("expected HUNYUAN_IMAGE")
	}
	if payload.Env["HUNYUAN_TRANSFORMER_DIR"] != hunyuan15DistilledI2VDir {
		t.Fatalf("i2v transformer: %q", payload.Env["HUNYUAN_TRANSFORMER_DIR"])
	}

	// Portrait → 480:832 (exact bucket for generate.py snap)
	cfg.VideoGeneration.Profile = hunyuanProfile15T2V
	cfg.VideoGeneration.Size = "480x832"
	payload, err = buildHunyuanVideoPayload(cfg, *cfg.VideoGeneration, "hunyuanvideo-1.5-t2v", "portrait", nil, time.Now().UTC(), "")
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["HUNYUAN_ASPECT_RATIO"] != "480:832" {
		t.Fatalf("portrait aspect: %q", payload.Env["HUNYUAN_ASPECT_RATIO"])
	}
}

func TestBuildHunyuan15MLXPayload(t *testing.T) {
	prevPlat := hunyuan15MLXPlatformErr
	hunyuan15MLXPlatformErr = func() error { return nil }
	t.Cleanup(func() { hunyuan15MLXPlatformErr = prevPlat })

	root := findRepoRoot(t)
	t.Setenv("ZEROLLAMA_REPO", root)

	base := t.TempDir()
	pack := filepath.Join(base, "HunyuanVideo-1.5-MLX")
	if err := os.MkdirAll(pack, 0o755); err != nil {
		t.Fatal(err)
	}
	venv := filepath.Join(base, "venv-hunyuan15-mlx")
	if err := os.MkdirAll(filepath.Join(venv, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "python3"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(venv, "bin", "pocketai-video"), []byte("#!/bin/sh\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	cfg := model.ConfigV2{
		ModalityBackends: map[string]string{model.ModalityVideoGeneration: model.BackendHunyuan},
		BackendPaths: map[string]string{
			"hunyuan15_mlx_dir":  pack,
			"hunyuan15_mlx_venv": venv,
		},
		VideoGeneration: &model.VideoGenerationConfig{
			Profile:    hunyuanProfile15T2VMLX,
			VRAMTier:   "uma",
			Size:       "832x480",
			Frames:     81,
			Steps:      10,
			TimeoutSec: 14400,
		},
	}
	payload, err := buildHunyuanVideoPayload(cfg, *cfg.VideoGeneration, "hunyuanvideo-1.5-t2v-mlx", "a horse runs", nil, time.Now().UTC(), "")
	if err != nil {
		t.Fatal(err)
	}
	if payload.Env["HUNYUAN_VARIANT"] != "t2v-mlx" {
		t.Fatalf("variant: %q", payload.Env["HUNYUAN_VARIANT"])
	}
	if payload.Env["HUNYUAN_MLX_DIR"] != pack {
		t.Fatalf("mlx dir: %q", payload.Env["HUNYUAN_MLX_DIR"])
	}
	if payload.Env["HUNYUAN_MLX_REVISION"] != "v1.1.0-bf16" {
		t.Fatalf("revision: %q", payload.Env["HUNYUAN_MLX_REVISION"])
	}
	if payload.Env["HUNYUAN_FRAMES"] != "81" || payload.Env["HUNYUAN_STEPS"] != "10" {
		t.Fatalf("frames/steps: %q/%q", payload.Env["HUNYUAN_FRAMES"], payload.Env["HUNYUAN_STEPS"])
	}
	if payload.Env["HUNYUAN_WIDTH"] != "832" || payload.Env["HUNYUAN_HEIGHT"] != "480" {
		t.Fatalf("canvas: %sx%s", payload.Env["HUNYUAN_WIDTH"], payload.Env["HUNYUAN_HEIGHT"])
	}
	if _, ok := payload.Env["HUNYUAN_CKPT_DIR"]; ok {
		t.Fatal("MLX payload must not set CUDA ckpt path")
	}
	if payload.Env["HUNYUAN_MLX_CLI"] == "" {
		t.Fatal("expected pocketai-video CLI path")
	}
}
