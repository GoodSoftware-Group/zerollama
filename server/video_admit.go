// Host-RAM / CPU admission for Wan video jobs.
//
// WHY: exclusive GPU stops chat from competing for VRAM, but Wan still runs as a
// host-RAM-heavy PyTorch child (mmgp shuttles + optional CPU VAE). Without a gate,
// a 16 GiB CT accepts TI2V, thrash-swaps through decode, pegs every core, and
// OOM-kills serve — the opposite of zerollama's job as coordinator.
package server

import (
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"strconv"
	"strings"

	"github.com/ollama/ollama/discover"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/format"
	"github.com/ollama/ollama/types/model"
)

type wanHostMem struct {
	TotalMemory uint64
	FreeMemory  uint64
}

// Overridable for tests.
var wanReadHostMem = func() (wanHostMem, error) {
	m, err := discover.GetCPUMem()
	if err != nil {
		return wanHostMem{}, err
	}
	return wanHostMem{TotalMemory: m.TotalMemory, FreeMemory: m.FreeMemory}, nil
}

// largestVisibleGPU returns the count of non-CPU devices and the largest TotalMemory.
func largestVisibleGPU() (gpus int, largestBytes uint64) {
	devices := discover.GPUDevices(context.Background(), nil)
	for _, d := range devices {
		lib := strings.ToLower(d.Library)
		if lib == "" || lib == "cpu" {
			continue
		}
		gpus++
		if d.TotalMemory > largestBytes {
			largestBytes = d.TotalMemory
		}
	}
	return gpus, largestBytes
}

// wanAnimate2GPUInventory returns visible GPU count and largest TotalMemory in bytes.
// Overridable for tests so admission gates do not need real hardware.
var wanAnimate2GPUInventory = func() (gpus int, largestBytes uint64) {
	devices := discover.GPUDevices(context.Background(), nil)
	for _, d := range devices {
		lib := strings.ToLower(d.Library)
		if lib == "" || lib == "cpu" {
			continue
		}
		gpus++
		if d.TotalMemory > largestBytes {
			largestBytes = d.TotalMemory
		}
	}
	return gpus, largestBytes
}

// wanDancerGPUInventory returns visible GPU count and smallest TotalMemory in bytes.
// Wan-Dancer asserts world_size==8 and each rank loads a full DiT; the weakest card gates.
// Overridable for tests.
var wanDancerGPUInventory = func() (gpus int, smallestBytes uint64) {
	devices := discover.GPUDevices(context.Background(), nil)
	for _, d := range devices {
		lib := strings.ToLower(d.Library)
		if lib == "" || lib == "cpu" {
			continue
		}
		gpus++
		if smallestBytes == 0 || d.TotalMemory < smallestBytes {
			smallestBytes = d.TotalMemory
		}
	}
	return gpus, smallestBytes
}

const (
	// Reserve host RAM for Go serve + embed + OS so Wan cannot RLIMIT itself into killing us.
	wanDefaultHostReserveGiB = 2
	// mmgp profile 5 + CPU VAE peaks well above 16 GiB (T5 shuttle + DiT pages + decode).
	wanMMGPCPUVAEMinHostGiB = 24
	// mmgp with GPU VAE still needs host for async shuttles / T5; far less than CPU decode.
	wanMMGPGPUVAEMinHostGiB = 12
	// CPU VAE without mmgp (e.g. 1.3b T2V on 16g).
	wanCPUVAEMinHostGiB  = 14
	wanDefaultOMPThreads = 2
)

// wanHostPlan is the coordinated host-side policy for one Wan job.
type wanHostPlan struct {
	VAECPU         string // "0" | "1"
	AllowGPUVAE    bool
	MinHostRAMGiB  int
	OMPThreads     int
	RlimitASGiB    int // 0 = unset
	HostReserveGiB int
}

func planWanHost(cfg model.VideoGenerationConfig) wanHostPlan {
	if isWanA14BMLXProfile(cfg.Profile) {
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanA14BMLXMinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	if isWanAnimate2MLXProfile(cfg.Profile) {
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanAnimate2MLXMinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	if isWanA14BCudaProfile(cfg.Profile) {
		// Both Q4 experts (~9.2 GiB each) stage on CPU before one moves to GPU.
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanA14BMinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	if isWanDancerProfile(cfg.Profile) {
		// Each of 8 ranks copies stage weights into CPU tensors (~48 GiB × 8).
		// MinHostRAMGiB is installed-box floor; free-RAM uses wanDancerMinFreeHostGiB in admit.
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanDancerMinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	if isWanAnimate2Profile(cfg.Profile) {
		// Animate-2 rank0 loads ~30.5 GiB DiT state dict on CPU (cpu_offload=True) before FSDP.
		// MinHostRAMGiB is the installed-box floor; free-RAM uses wanAnimate2MinFreeHostGiB in admit.
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanAnimate2MinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	if isWanAnimateProfile(cfg.Profile) {
		// Animate DiT is fully on GPU; host holds T5 (~11 GiB until unload) + pose ONNX.
		plan := wanHostPlan{
			VAECPU:         "0",
			AllowGPUVAE:    true,
			MinHostRAMGiB:  wanAnimateMinHostGiB,
			OMPThreads:     wanOMPThreads(),
			HostReserveGiB: wanHostReserveGiB(),
		}
		if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
			if n, err := strconv.Atoi(v); err == nil && n > plan.MinHostRAMGiB {
				plan.MinHostRAMGiB = n
			}
		}
		plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
		return plan
	}
	mmgp := wanMMGP(cfg) == "1"
	vaeCPU := wanVAECPUResolved(cfg, mmgp)
	plan := wanHostPlan{
		VAECPU:         vaeCPU,
		AllowGPUVAE:    vaeCPU == "0" && mmgp,
		MinHostRAMGiB:  wanMinHostRAMGiB(cfg, mmgp, vaeCPU == "1"),
		OMPThreads:     wanOMPThreads(),
		HostReserveGiB: wanHostReserveGiB(),
	}
	plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
	return plan
}

// wanVAECPUResolved picks VAE placement. Explicit ZEROLLAMA_WAN_VAE_CPU wins.
// Under mmgp, default GPU VAE — CPU VAE + mmgp both thrash host RAM on ≤24 GiB boxes.
func wanVAECPUResolved(cfg model.VideoGenerationConfig, mmgp bool) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_VAE_CPU")); v != "" {
		return v
	}
	if mmgp {
		return "0"
	}
	if cfg.VRAMTier == "16g" {
		return "1"
	}
	return "0"
}

func wanMinHostRAMGiB(cfg model.VideoGenerationConfig, mmgp, vaeCPU bool) int {
	computed := 8
	switch {
	case mmgp && vaeCPU:
		computed = wanMMGPCPUVAEMinHostGiB
	case mmgp:
		computed = wanMMGPGPUVAEMinHostGiB
	case vaeCPU:
		computed = wanCPUVAEMinHostGiB
	}
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			force := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE"))
			if force == "1" || strings.EqualFold(force, "true") {
				return n
			}
			// WHY raise-only: serve_gpu_example exports :-14; that must not undercut
			// mmgp+CPU VAE's 24 GiB floor and re-enable thrash-OOM on 16 GiB CTs.
			if n > computed {
				return n
			}
		}
	}
	return computed
}

func wanOMPThreads() int {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_OMP_NUM_THREADS")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	n := runtime.NumCPU() / 4
	if n < wanDefaultOMPThreads {
		n = wanDefaultOMPThreads
	}
	if n > 4 {
		n = 4
	}
	return n
}

// videoBackendErr rejects video_generation backends the handler cannot run.
// WHY shared: the auto-router filters video_gen candidates with the same rule the
// handler enforces (docs/design/surfaces/auto-router.md §6.5), so a routed request never 400s here.
func videoBackendErr(backend string) error {
	switch backend {
	case model.BackendWan, model.BackendLTX, model.BackendH3, model.BackendHunyuan:
		return nil
	case model.BackendRIFE:
		return errors.New("video_generation backend \"rife\" is reserved but not implemented yet")
	default:
		return fmt.Errorf("video_generation backend must be %q, %q, %q, or %q (got %q)", model.BackendWan, model.BackendLTX, model.BackendH3, model.BackendHunyuan, backend)
	}
}

// validateVideoPlan checks keyframe support and platform for a resolved backend + profile.
// All failures are client errors (400). Pure apart from reading GOOS.
func validateVideoPlan(backend string, cfg model.VideoGenerationConfig, opts map[string]any, keyframeLabels []string) error {
	if backend == model.BackendWan {
		switch {
		case isWanA14BMLXProfile(cfg.Profile):
			if err := validateWanA14BMLXPlan(cfg, keyframeLabels); err != nil {
				return err
			}
		case isWanAnimate2MLXProfile(cfg.Profile):
			if err := validateWanAnimate2MLXPlan(cfg, opts); err != nil {
				return err
			}
		case isWanA14BCudaProfile(cfg.Profile):
			if err := validateWanA14BCudaPlan(cfg, opts, keyframeLabels); err != nil {
				return err
			}
		case isWanDancerProfile(cfg.Profile):
			if err := validateWanDancerPlan(cfg, opts); err != nil {
				return err
			}
		case isWanAnimate2Profile(cfg.Profile):
			if err := validateWanAnimate2Plan(cfg, opts); err != nil {
				return err
			}
		case isWanAnimateProfile(cfg.Profile):
			if err := validateWanAnimatePlan(cfg, opts); err != nil {
				return err
			}
		default:
			if err := validateWanKeyframes(cfg.Profile, keyframeLabels); err != nil {
				return err
			}
		}
	}
	// Darwin ltx-mlx I2V: first still is --image. LTX-2.5 Wan2GP: start/end stills (image_start/image_end).
	// LTXV 0.9.8 Wan2GP distilled remains T2V-only.
	if backend == model.BackendLTX && len(keyframeLabels) > 0 && !isLtxMLXJob(cfg) && !isLtx25Profile(cfg.Profile) {
		return errors.New("ltx Wan2GP LTXV distilled T2V does not support keyframes; use ltx2.5-22b-distilled for start/end control")
	}
	if backend == model.BackendLTX && isLtxMLXJob(cfg) {
		if err := errLtxMLXUnsupportedPlatform(); err != nil {
			return err
		}
		if err := validateLtxMLXLastFrame(opts, keyframeLabels); err != nil {
			return err
		}
	}
	if backend == model.BackendH3 && len(keyframeLabels) > 0 {
		return errors.New("h3 T2VA does not support keyframes yet")
	}
	if backend == model.BackendHunyuan {
		switch {
		case isHunyuan15MLXProfile(cfg.Profile):
			if err := validateHunyuan15MLXPlan(cfg, keyframeLabels); err != nil {
				return err
			}
		case isHunyuan15CudaProfile(cfg.Profile):
			if err := validateHunyuan15CudaPlan(cfg, opts, keyframeLabels); err != nil {
				return err
			}
		default:
			return fmt.Errorf("unsupported hunyuan video_generation profile %q", cfg.Profile)
		}
	}
	return nil
}

// admitVideoHostRAM applies the host-RAM floor for backend + profile (503 class on failure).
// Read-only: it probes meminfo and never stages anything, so the auto-router can call it as
// a dry run before choosing a video_gen candidate. GPU placement stays in the Python job
// (scripts/video/cuda_device.py best_fit) — this only answers "can this host start it now".
func admitVideoHostRAM(backend string, cfg model.VideoGenerationConfig) error {
	switch {
	case backend == model.BackendLTX && !isLtxMLXJob(cfg):
		return admitLtxHostRAM(cfg)
	case backend == model.BackendH3:
		if isH3Wan2GPJob(cfg) {
			return admitH3HostRAM(cfg)
		}
		// Darwin video-cli H3: host DiT+VAE — no Wan 16g GPU/RAM admit.
		return nil
	case backend == model.BackendHunyuan:
		return admitHunyuan15(cfg)
	default:
		if isWanA14BMLXProfile(cfg.Profile) {
			return admitWanA14BMLXHostRAM(cfg)
		}
		if isWanAnimate2MLXProfile(cfg.Profile) {
			return admitWanAnimate2MLXHostRAM(cfg)
		}
		if isWanA14BCudaProfile(cfg.Profile) {
			if err := admitWanA14BGPU(cfg); err != nil {
				return err
			}
			return admitWanA14BHostRAM(cfg)
		}
		if isWanDancerProfile(cfg.Profile) {
			if err := admitWanDancerGPU(cfg); err != nil {
				return err
			}
			return admitWanDancerHostRAM(cfg)
		}
		if isWanAnimate2Profile(cfg.Profile) {
			if err := admitWanAnimate2GPU(cfg); err != nil {
				return err
			}
			return admitWanAnimate2HostRAM(cfg)
		}
		return admitWanHostRAM(cfg, planWanHost(cfg))
	}
}

// hostRAMFloor is the installed/free GiB gate shared by Wan A14B and Hunyuan 1.5.
// raiseTotal applies overrideEnv to the installed floor when it exceeds minTotalGiB
// (Wan planWanHost). The free floor rises only when forceEnv is 1/true.
type hostRAMFloor struct {
	warnName    string
	minTotalGiB int
	minFreeGiB  int
	overrideEnv string
	forceEnv    string
	raiseTotal  bool
	totalErr    func(needGiB int, have string) error
	freeErr     func(needGiB int, have string) error
}

func admitHostRAMFloor(f hostRAMFloor) error {
	mem, err := wanReadHostMem()
	if err != nil {
		slog.Warn(f.warnName+": meminfo unavailable; allowing submit", "error", err)
		return nil
	}
	minTotal := f.minTotalGiB
	minFree := f.minFreeGiB
	if f.overrideEnv != "" {
		if v := strings.TrimSpace(envconfig.Var(f.overrideEnv)); v != "" {
			if n, err := strconv.Atoi(v); err == nil {
				if f.raiseTotal && n > minTotal {
					minTotal = n
				}
				if n > f.minFreeGiB {
					force := strings.TrimSpace(envconfig.Var(f.forceEnv))
					if force == "1" || strings.EqualFold(force, "true") {
						minFree = n
					}
				}
			}
		}
	}
	if mem.TotalMemory > 0 && mem.TotalMemory < uint64(minTotal)*format.GibiByte {
		return f.totalErr(minTotal, format.HumanBytes2(mem.TotalMemory))
	}
	if mem.FreeMemory > 0 && mem.FreeMemory < uint64(minFree)*format.GibiByte {
		return f.freeErr(f.minFreeGiB, format.HumanBytes2(mem.FreeMemory))
	}
	slog.Info(f.warnName+" ok",
		"min_total_gib", minTotal,
		"min_free_gib", f.minFreeGiB,
		"total", format.HumanBytes2(mem.TotalMemory),
		"available", format.HumanBytes2(mem.FreeMemory),
	)
	return nil
}

// admitWanDancerGPU refuses when the smallest visible GPU is under ~80 GiB (A800-class).
// Exact GPU count is validate (400); this is capacity (503). 1 GiB slack for discovery under-report.
func admitWanDancerGPU(cfg model.VideoGenerationConfig) error {
	gpus, smallestBytes := wanDancerGPUInventory()
	if gpus == 0 {
		return fmt.Errorf("wan-dancer-14b requires CUDA GPUs (published recipe: 8×A800 80GB); none discovered")
	}
	need := uint64(wanDancerMinGPUGiB)*format.GibiByte - format.GibiByte // ≥79 GiB ≈ A800-class
	if smallestBytes < need {
		return fmt.Errorf("wan-dancer-14b needs ≥%d GiB on every GPU (A800-class); smallest visible is %s", wanDancerMinGPUGiB, format.HumanBytes2(smallestBytes))
	}
	_ = cfg
	return nil
}

// admitWanDancerHostRAM: installed ≥512 GiB and free ≥448 GiB (8 ranks × ~48 GiB CPU copies).
func admitWanDancerHostRAM(cfg model.VideoGenerationConfig) error {
	plan := planWanHost(cfg)
	mem, err := wanReadHostMem()
	if err != nil {
		slog.Warn("wan dancer host admission: meminfo unavailable; allowing submit", "error", err)
		return nil
	}
	needTotal := uint64(plan.MinHostRAMGiB) * format.GibiByte
	needFree := uint64(wanDancerMinFreeHostGiB) * format.GibiByte
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > wanDancerMinFreeHostGiB {
			force := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE"))
			if force == "1" || strings.EqualFold(force, "true") {
				needFree = uint64(n) * format.GibiByte
			}
		}
	}
	// 2 GiB slack: a "512 GiB" box often reports a few GiB under 512×2³⁰ (firmware / reserved).
	const totalSlack = 2 * format.GibiByte
	if mem.TotalMemory > 0 && mem.TotalMemory+totalSlack < needTotal {
		return fmt.Errorf("host RAM too small for wan-dancer-14b: need ≥%d GiB total (have %s); each of 8 ranks copies ~48 GiB stage weights onto the host", plan.MinHostRAMGiB, format.HumanBytes2(mem.TotalMemory))
	}
	if mem.FreeMemory > 0 && mem.FreeMemory < needFree {
		return fmt.Errorf("insufficient free host RAM for wan-dancer-14b: need ≥%d GiB MemAvailable (have %s) for 8× CPU weight copies", wanDancerMinFreeHostGiB, format.HumanBytes2(mem.FreeMemory))
	}
	slog.Info("wan dancer host admission ok",
		"min_total_gib", plan.MinHostRAMGiB,
		"min_free_gib", wanDancerMinFreeHostGiB,
		"total", format.HumanBytes2(mem.TotalMemory),
		"available", format.HumanBytes2(mem.FreeMemory),
	)
	return nil
}

// admitWanAnimate2GPU refuses before NCCL when no visible GPU has ~80 GiB total VRAM.
// One Animate-2 shard is A800-class; a 16/24 GiB card cannot hold the unsharded load.
// Allow 1 GiB slack so discovery reporting 79.x GiB for an 80 GB card still passes.
func admitWanAnimate2GPU(cfg model.VideoGenerationConfig) error {
	gpus, largestBytes := wanAnimate2GPUInventory()
	if gpus == 0 {
		return fmt.Errorf("wan2.2-animate-2-14b requires CUDA GPUs (published recipe: 8×A800 @720p / 2×A800 @480p); none discovered")
	}
	need := uint64(wanAnimate2MinGPUGiB)*format.GibiByte - format.GibiByte // ≥79 GiB ≈ A800-class
	if largestBytes < need {
		return fmt.Errorf("wan2.2-animate-2-14b needs ≥%d GiB on the largest GPU (A800-class shard); largest visible is %s — 16/24 GiB cards cannot hold the unsharded DiT", wanAnimate2MinGPUGiB, format.HumanBytes2(largestBytes))
	}
	_ = cfg
	return nil
}

// admitWanAnimate2HostRAM: installed RAM ≥64 GiB (box class) and free ≥40 GiB (state-dict load).
// Generic admitWanHostRAM uses one floor for both; that would refuse a 128 GiB host with 50 GiB free.
func admitWanAnimate2HostRAM(cfg model.VideoGenerationConfig) error {
	plan := planWanHost(cfg)
	mem, err := wanReadHostMem()
	if err != nil {
		slog.Warn("wan animate2 host admission: meminfo unavailable; allowing submit", "error", err)
		return nil
	}
	needTotal := uint64(plan.MinHostRAMGiB) * format.GibiByte
	needFree := uint64(wanAnimate2MinFreeHostGiB) * format.GibiByte
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > wanAnimate2MinFreeHostGiB {
			force := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MIN_HOST_RAM_FORCE"))
			if force == "1" || strings.EqualFold(force, "true") {
				needFree = uint64(n) * format.GibiByte
			}
		}
	}
	if mem.TotalMemory > 0 && mem.TotalMemory < needTotal {
		return fmt.Errorf("host RAM too small for wan2.2-animate-2-14b: need ≥%d GiB total (have %s); rank0 loads ~30.5 GiB DiT state dict on CPU before FSDP", plan.MinHostRAMGiB, format.HumanBytes2(mem.TotalMemory))
	}
	if mem.FreeMemory > 0 && mem.FreeMemory < needFree {
		return fmt.Errorf("insufficient free host RAM for wan2.2-animate-2-14b: need ≥%d GiB MemAvailable (have %s) for CPU state-dict load", wanAnimate2MinFreeHostGiB, format.HumanBytes2(mem.FreeMemory))
	}
	slog.Info("wan animate2 host admission ok",
		"min_total_gib", plan.MinHostRAMGiB,
		"min_free_gib", wanAnimate2MinFreeHostGiB,
		"total", format.HumanBytes2(mem.TotalMemory),
		"available", format.HumanBytes2(mem.FreeMemory),
	)
	return nil
}

// admitH3HostRAM rejects Wan2GP MiniMax-H3 jobs that cannot stage DiT+TE without thrashing.
// Floor defaults to 32 GiB (full) / 24 GiB (pruned); raise via ZEROLLAMA_H3_MIN_HOST_RAM_GIB.
func admitH3HostRAM(cfg model.VideoGenerationConfig) error {
	minGiB := h3Wan2GPMinHostGiB
	if isH3Wan2GPPrunedProfile(cfg.Profile) {
		minGiB = h3Wan2GPPrunedMinHostGiB
	}
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MIN_HOST_RAM_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			force := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MIN_HOST_RAM_FORCE"))
			if force == "1" || strings.EqualFold(force, "true") || n > minGiB {
				minGiB = n
			}
		}
	}
	plan := wanHostPlan{
		VAECPU:         "0",
		AllowGPUVAE:    true,
		MinHostRAMGiB:  minGiB,
		OMPThreads:     wanOMPThreads(),
		HostReserveGiB: wanHostReserveGiB(),
	}
	plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
	return admitWanHostRAM(cfg, plan)
}

// admitLtxHostRAM rejects LTX jobs that cannot start without thrashing the CT.
// Floors: 13B=12 GiB, 2B=8 GiB, LTX-2.5=72 GiB. Profile-specific env wins:
// ZEROLLAMA_LTX13B_MIN_HOST_RAM_GIB / ZEROLLAMA_LTX2B_MIN_HOST_RAM_GIB /
// ZEROLLAMA_LTX25_MIN_HOST_RAM_GIB. Legacy ZEROLLAMA_LTX_MIN_HOST_RAM_GIB applies
// only to the 13B class (not 2.5) so a 72 raise for 22B does not falsely gate 13B.
func admitLtxHostRAM(cfg model.VideoGenerationConfig) error {
	minGiB := ltxDefaultMinHostGiB
	profileEnv := "ZEROLLAMA_LTX13B_MIN_HOST_RAM_GIB"
	switch {
	case isLtx25Profile(cfg.Profile):
		minGiB = ltx25MinHostGiB
		profileEnv = "ZEROLLAMA_LTX25_MIN_HOST_RAM_GIB"
	case isLtx2BProfile(cfg.Profile):
		minGiB = ltx2bMinHostGiB
		profileEnv = "ZEROLLAMA_LTX2B_MIN_HOST_RAM_GIB"
	}
	force := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MIN_HOST_RAM_FORCE"))
	forceOn := force == "1" || strings.EqualFold(force, "true")
	if v := strings.TrimSpace(envconfig.Var(profileEnv)); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			if forceOn || n > minGiB {
				minGiB = n
			}
		}
	} else if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MIN_HOST_RAM_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			// Shared legacy knob: 13B class only (unless FORCE applies to all).
			if isLtx25Profile(cfg.Profile) || isLtx2BProfile(cfg.Profile) {
				if forceOn {
					minGiB = n
				}
			} else if forceOn || n > minGiB {
				minGiB = n
			}
		}
	}
	plan := wanHostPlan{
		VAECPU:         "0",
		AllowGPUVAE:    true,
		MinHostRAMGiB:  minGiB,
		OMPThreads:     wanOMPThreads(),
		HostReserveGiB: wanHostReserveGiB(),
	}
	plan.RlimitASGiB = wanRlimitASGiB(plan.HostReserveGiB)
	err := admitWanHostRAM(cfg, plan)
	if err != nil && isLtx25Profile(cfg.Profile) {
		return fmt.Errorf("%s — LTX-2.5 stages ~19 GiB DiT + ~13 GiB Gemma4 in host RAM via mmgp (astra peak ~54 GiB RSS before OOM). Free RAM/swap first, stop competing GPU apps, or use ltxv-13b-distilled:16g / ltxv-2b-distilled:lab", err.Error())
	}
	return err
}

func wanHostReserveGiB() int {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_HOST_RESERVE_GIB")); v != "" {
		if n, err := strconv.Atoi(v); err == nil && n >= 0 {
			return n
		}
	}
	return wanDefaultHostReserveGiB
}

func wanRlimitASGiB(reserveGiB int) int {
	// WHY default off: RLIMIT_AS caps *virtual* address space. CUDA maps GPU VRAM into
	// the process VA — a 14 GiB AS on a 16 GiB host makes cudaGetDeviceCount fail with
	// "out of memory" before any real alloc. Containment is host admission + OMP caps;
	// operators who want a hard AS cap set ZEROLLAMA_WAN_RLIMIT_AS_GIB explicitly
	// (use a large value, e.g. 96+, not host_RAM−reserve).
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_RLIMIT_AS_GIB")); v != "" {
		if v == "0" || strings.EqualFold(v, "off") {
			return 0
		}
		if n, err := strconv.Atoi(v); err == nil && n > 0 {
			return n
		}
	}
	_ = reserveGiB
	return 0
}

// admitWanHostRAM rejects configs that cannot run without thrashing the CT.
// Checks TotalMemory (box class) and FreeMemory (can start now).
func admitWanHostRAM(cfg model.VideoGenerationConfig, plan wanHostPlan) error {
	need := uint64(plan.MinHostRAMGiB) * format.GibiByte
	mem, err := wanReadHostMem()
	if err != nil {
		slog.Warn("wan host admission: meminfo unavailable; allowing submit", "error", err)
		return nil
	}
	total := mem.TotalMemory
	free := mem.FreeMemory
	if total > 0 && total < need {
		return fmt.Errorf(
			"host RAM too small for this Wan plan: need ≥%d GiB total (have %s); mmgp_cpu_vae needs ~%d GiB, mmgp+gpu_vae ~%d GiB — raise CT RAM, set ZEROLLAMA_WAN_VAE_CPU=0 with WAN_MMGP=1, or ZEROLLAMA_WAN_MIN_HOST_RAM_GIB to override",
			plan.MinHostRAMGiB, format.HumanBytes2(total), wanMMGPCPUVAEMinHostGiB, wanMMGPGPUVAEMinHostGiB,
		)
	}
	// Free must cover the working set; leave reserve for serve (already outside need when
	// need is based on profile — still require free ≥ need - small reclaim slack is wrong;
	// require free ≥ need so we don't start into swap thrash).
	if free > 0 && free < need {
		return fmt.Errorf(
			"insufficient free host RAM for Wan: need ≥%d GiB MemAvailable (have %s); unload other workloads or retry — zerollama refuses to start a job that would thrash the box",
			plan.MinHostRAMGiB, format.HumanBytes2(free),
		)
	}
	slog.Info("wan host admission ok",
		"min_gib", plan.MinHostRAMGiB,
		"total", format.HumanBytes2(total),
		"available", format.HumanBytes2(free),
		"vae_cpu", plan.VAECPU,
		"mmgp", wanMMGP(cfg),
		"omp_threads", plan.OMPThreads,
		"rlimit_as_gib", plan.RlimitASGiB,
	)
	return nil
}

func applyWanHostPlanEnv(env map[string]string, plan wanHostPlan) {
	env["WAN_VAE_CPU"] = plan.VAECPU
	if plan.AllowGPUVAE {
		env["WAN_ALLOW_GPU_VAE"] = "1"
	}
	omp := strconv.Itoa(plan.OMPThreads)
	env["WAN_OMP_NUM_THREADS"] = omp
	env["OMP_NUM_THREADS"] = omp
	env["MKL_NUM_THREADS"] = omp
	env["OPENBLAS_NUM_THREADS"] = omp
	env["TORCH_NUM_THREADS"] = omp
	env["NUMEXPR_NUM_THREADS"] = omp
	if plan.RlimitASGiB > 0 {
		env["WAN_RLIMIT_AS_GIB"] = strconv.Itoa(plan.RlimitASGiB)
	}
	env["WAN_HOST_RESERVE_GIB"] = strconv.Itoa(plan.HostReserveGiB)
}
