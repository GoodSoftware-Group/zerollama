// Wan text-to-video HTTP handlers (OpenAI /v1/videos).
//
// Why not the Python runtime or ggml runner: Wan needs a long PyTorch subprocess and
// multi-GB checkpoints outside Ollama blobs. We queue run_script on the embedded training
// worker so VRAM handoff, defer-when-busy, and PROGRESS logging match training T6.
// Go owns registry validation, payload/env assembly, artifact paths, and OpenAI status mapping.
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/middleware"
	"github.com/ollama/ollama/openai"
	"github.com/ollama/ollama/server/media"
	"github.com/ollama/ollama/server/modality"
	"github.com/ollama/ollama/types/model"
	"github.com/ollama/ollama/x/trainingworker"
)

const (
	wanProfile21T2V13B        = "wan2.1-t2v-1.3b"
	wanProfile22TI2V5B        = "wan2.2-ti2v-5b"
	wanProfile22Animate14B    = "wan2.2-animate-14b"
	wanProfile22Animate2_14B  = "wan2.2-animate-2-14b"
	wanProfileDancer14B       = "wan-dancer-14b"
	wanAnimateDefaultFPS      = 30
	wanAnimateDefaultMaxSec   = 5
	wanAnimateMaxSecondsCap   = 15
	wanAnimateMinHostGiB      = 24
	wanAnimateTimeoutSec      = 7200
	wanAnimate2DefaultFPS     = 24
	wanAnimate2DefaultGuide   = 3.0
	wanAnimate2MinHostGiB     = 64 // box class (installed RAM)
	wanAnimate2MinFreeHostGiB = 40 // free for ~30.5 GiB CPU state-dict + headroom
	wanAnimate2MinGPUGiB      = 80
	wanAnimate2MinGPUs        = 2 // published 2×A800 @480p; one card is unsharded load
	wanAnimate2MinGPUs720p    = 8
	wanAnimate2MaxArea2GPU    = 832 * 480 // 2×A800 480p ceiling from upstream README
	wanAnimate2TimeoutSec     = 7200
	wanDancerDefaultMaxSec    = 60
	wanDancerMaxSecondsCap    = 90
	wanDancerMinSeconds       = 5 // one local window is 149 frames @ 30fps
	wanDancerMinHostGiB       = 512
	wanDancerMinFreeHostGiB   = 448
	wanDancerMinGPUGiB        = 80
	wanDancerExactGPUs        = 8
	wanDancerGlobalSteps      = 48
	wanDancerLocalSteps       = 24
	wanDancerCfgScale         = 5
	wanDancerTimeoutSec       = 14400
	ltxProfile13BDistill      = "ltxv-13b-distilled"
	ltxProfile2BDistill       = "ltxv-2b-distilled"
	ltxProfile2BMlx           = "ltxv-2b-mlx"
	ltxProfile13BMlx          = "ltxv-13b-mlx"
	ltxProfile25Distill       = "ltx2.5-22b-distilled" // Wan2GP ltx2_25_22B_distilled + control
	h3ProfileTinyT2VA         = "h3-tiny-t2va"
	h3Profile768T2VA          = "h3-768-t2va"
	h3ProfileFL2VAFull        = "h3-fl2va-full"
	h3ProfileFL2VAPruned      = "h3-fl2va-pruned"
	h3RunnerWan2GP            = "h3-wan2gp"
	wan22MaxFrames16g         = 81
	ltx16gDefaultFrames       = 17
	ltx2bDefaultSize          = "512x512"
	ltx2bDefaultSteps         = 8
	ltx25DefaultSize          = "1280x704"
	ltx25DefaultSteps         = 8
	ltx25DefaultFrames        = 97 // ~4s @ 24fps; Wan2GP sample uses 241 — admit longer via manifest
	ltx25TimeoutSec           = 7200
	// Measured astra OOM (2026-10-02): serve RSS peaked ~54 GiB while mmgp restaged
	// 19 GiB DiT + 13 GiB Gemma4; 48 GiB MemAvailable was not enough headroom with
	// desktop/irodori/swap pressure. Require 72 GiB free or refuse before thrash.
	ltx25MinHostGiB          = 72
	ltxMlxDefaultSize        = "768x480"
	ltxMlxDefaultSteps       = 4
	ltxMlx13BDefaultSize     = "1280x720" // ltx-mlx --resolution 720p is height 720, width 1280
	ltxMlx13BDefaultSteps    = 8
	ltxMlx13BDefaultFrames   = 41
	ltxMlx13BTimeoutSec      = 1800
	ltxMlxTimeoutSec         = 600
	ltx2bMinHostGiB          = 8 // 2B fp8 + T5; see docs/design/media/ltx-t2v.md
	h3TinyFrames             = 5
	h3TinyDefaultSteps       = 2
	h3768DefaultSteps        = 8
	h3DefaultDitLayers       = 50
	h3MaxDitLayers           = 50
	h3TinySize               = "32x32"
	h3768Size                = "768x768"
	ltxDefaultTimeoutSec     = 2700
	h3DefaultTimeoutSec      = 900
	h3768TimeoutSec          = 14400
	h3Wan2GPTimeoutSec       = 7200 // full FL2VA 33B + mmgp on consumer GPU
	h3Wan2GPDefaultFrames    = 17
	h3Wan2GPDefaultSteps     = 8
	h3Wan2GPDefaultSize      = "480x832" // Wan2GP H3 common portrait-ish
	h3Wan2GPMinHostGiB       = 32        // DiT+TE staging; astra has ~125 GiB
	h3Wan2GPPrunedMinHostGiB = 24
	ltxDefaultMinHostGiB     = 12 // Wan mmgp+GPU-VAE class; see docs/design/media/ltx-t2v.md
)

type wanVideoJobPayload struct {
	ScriptPath  string            `json:"script_path"`
	PythonBin   string            `json:"python_bin,omitempty"`
	WorkingDir  string            `json:"working_dir,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
	Timeout     int               `json:"timeout"`
	OutputPath  string            `json:"output_path"`
	SubmittedAt string            `json:"submitted_at,omitempty"`
	VideoModel  string            `json:"video_model,omitempty"`
	VideoSize   string            `json:"video_size,omitempty"`
}

// VideoCreateHandler accepts POST /v1/videos and queues a Wan run_script job.
// QueueOnBusy is always true so inference-first hosts get defer-* ids instead of 409 storms.
// PrepareForTraining (inside submit) unloads ggml/runtime before Wan grabs the GPU.
// acquireVideoExclusiveGPU then holds fulfillment=exclusive + BLOCK_INFERENCE until the
// job is terminal — WHY: request-scoped chat fulfillment ends when POST returns, but Wan
// runs for tens of minutes and must not share a 16GB card with llama-server reloads.
func (s *Server) VideoCreateHandler(c *gin.Context) {
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}

	v, ok := c.Get(middleware.CtxKeyVideoCreateRequest)
	if !ok {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, "missing video request"))
		return
	}
	req := v.(openai.VideoCreateRequest)

	if served, err := applyModelAlias(c, req.Model); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	} else {
		req.Model = served
	}
	if routed, rerr := s.routeForSurface(c, req.Model, videoRouteSignals(req)); rerr != nil {
		writeRouterError(c, rerr.dec, rerr.err)
		return
	} else {
		req.Model = routed
	}

	modelRef, err := parseAndValidateModelRef(req.Model)
	if err != nil {
		writeModelRefParseError(c, err, http.StatusBadRequest, "model is required")
		return
	}
	if modelRef.Source == modelSourceCloud {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "cloud models are not supported for local video generation"))
		return
	}

	name, err := getExistingName(modelRef.Name)
	if err != nil {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, fmt.Sprintf("could not resolve model %q: %v", req.Model, err)))
		return
	}

	m, err := GetModel(name.String())
	if err != nil {
		if errors.Is(err, fs.ErrNotExist) || os.IsNotExist(err) {
			c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, fmt.Sprintf("model '%s' not found", req.Model)))
			return
		}
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}

	if err := m.CheckCapabilities(model.CapabilityVideoGen); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, fmt.Sprintf("%q does not support video generation", req.Model)))
		return
	}

	backend := modality.BackendFor(m.Config, model.ModalityVideoGeneration)
	if err := videoBackendErr(backend); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	cfg, err := resolveVideoGenerationConfig(m, req)
	if err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	mediaSession, keyframeLabels, err := media.ParseKeyframeRefs(req.Options)
	if err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}
	if err := validateVideoPlan(backend, cfg, req.Options, keyframeLabels); err != nil {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	var keyframeDir string
	if (isWanA14BI2VProfile(cfg.Profile) || isHunyuan15I2VProfile(cfg.Profile)) && media.OptionString(req.Options, "reference_image") != "" {
		a14bSession, referLabel, aerr := media.ParseA14BImageRef(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel}
		_, metas, missing, rerr := store.ResolveMany(a14bSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(a14bSession, missing))
			return
		}
		refKindMsg := "wan2.2-i2v-a14b reference_image must be an image"
		stagingPrefix := "a14b"
		if isHunyuan15I2VProfile(cfg.Profile) {
			refKindMsg = "hunyuanvideo-1.5-i2v reference_image must be an image"
			stagingPrefix = "hunyuan"
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(a14bSession, []string{referLabel}, refKindMsg))
			return
		}
		stagingID := fmt.Sprintf("%s-%d", stagingPrefix, time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		missing, err = store.Materialize(a14bSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(a14bSession, missing))
			return
		}
	} else if isWanDancerProfile(cfg.Profile) {
		dancerSession, referLabel, musicLabel, aerr := media.ParseDancerMediaRefs(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel, musicLabel}
		_, metas, missing, rerr := store.ResolveMany(dancerSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(dancerSession, missing))
			return
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(dancerSession, []string{referLabel}, "wan dancer reference_image must be an image"))
			return
		}
		if metas[1].Kind != media.KindAudio {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(dancerSession, []string{musicLabel}, "wan dancer music must be audio"))
			return
		}
		stagingID := fmt.Sprintf("dancer-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// Materialize order: 000 = reference image, 001 = music.
		missing, err = store.Materialize(dancerSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(dancerSession, missing))
			return
		}
	} else if isWanAnimateFamilyProfile(cfg.Profile) {
		animateSession, referLabel, drivingLabel, aerr := media.ParseAnimateMediaRefs(req.Options)
		if aerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, aerr.Error()))
			return
		}
		store := getMediaStore()
		labels := []string{referLabel, drivingLabel}
		_, metas, missing, rerr := store.ResolveMany(animateSession, labels)
		if rerr != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, rerr.Error()))
			return
		}
		if len(missing) > 0 {
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(animateSession, missing))
			return
		}
		if metas[0].Kind != media.KindImage {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(animateSession, []string{referLabel}, "wan animate reference_image must be an image"))
			return
		}
		if metas[1].Kind != media.KindVideo {
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(animateSession, []string{drivingLabel}, "wan animate driving_video must be a video"))
			return
		}
		stagingID := fmt.Sprintf("anim-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// Materialize order: 000 = reference image, 001 = driving video.
		missing, err = store.Materialize(animateSession, labels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(animateSession, missing))
			return
		}
	} else if len(keyframeLabels) > 0 {
		store := getMediaStore()
		paths, metas, missing, err := store.ResolveMany(mediaSession, keyframeLabels)
		if err != nil {
			c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
			return
		}
		if len(missing) > 0 {
			// WHY structured media_missing: agents re-PUT listed labels without scraping messages.
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(mediaSession, missing))
			return
		}
		_ = paths
		var bad []string
		for i, meta := range metas {
			if meta.Kind != media.KindImage {
				bad = append(bad, keyframeLabels[i])
			}
		}
		if len(bad) > 0 {
			// WHY reject video here: Wan TI2V keyframes are stills; kind=video is reserved for morph / animate driving.
			c.JSON(http.StatusBadRequest, openai.NewMediaTypeMismatchError(mediaSession, bad, "wan keyframes must be images; upload video clips for animate driving_video"))
			return
		}
		stagingID := fmt.Sprintf("kf-%d", time.Now().UnixNano())
		keyframeDir = filepath.Join(videoArtifactRoot(), "keyframes", stagingID)
		// WHY materialize: freeze CAS into staging so LRU eviction cannot race a long Wan job.
		missing, err = store.Materialize(mediaSession, keyframeLabels, keyframeDir)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		if len(missing) > 0 {
			_ = os.RemoveAll(keyframeDir)
			c.JSON(http.StatusBadRequest, openai.NewMediaMissingError(mediaSession, missing))
			return
		}
	}

	opts := req.Options
	if opts == nil {
		opts = map[string]any{}
	}
	videoHints := mlxScheduleHints{
		Route:    "video_generation",
		Modality: mlxModalityVideoGeneration,
		Stream:   false,
	}
	if err := s.waitRequestQoS(c.Request.Context(), nil, opts, videoHints); err != nil {
		if keyframeDir != "" {
			// WHY cleanup on QoS fail: materialize already wrote staging; do not orphan kf-* dirs.
			_ = os.RemoveAll(keyframeDir)
		}
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			c.JSON(http.StatusRequestTimeout, openai.NewError(http.StatusRequestTimeout, err.Error()))
			return
		}
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
		return
	}

	seed := req.Seed
	if seed == nil && req.Options != nil {
		if v, ok := req.Options["seed"]; ok {
			s := int64FromAny(v)
			seed = &s
		}
	}

	// WHY before payload/submit: refuse plans that will thrash host RAM into killing serve.
	// Exclusive GPU only coordinates VRAM/chat — host admission is the missing half.
	if err := admitVideoHostRAM(backend, cfg); err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
		return
	}

	createdAt := time.Now().UTC()
	payload, err := buildVideoJobPayload(backend, m.Config, cfg, req.Model, req.Prompt, seed, createdAt, keyframeDir, req.Options)
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, err.Error()))
		return
	}

	raw, err := json.Marshal(payload)
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}

	queueOnBusy := true
	res, err := s.submitTrainingJob(c.Request.Context(), "run_script", raw, TrainingSubmitOptions{
		QueueOnBusy: &queueOnBusy,
	})
	if err != nil {
		if keyframeDir != "" {
			_ = os.RemoveAll(keyframeDir)
		}
		if TrainingSubmitMisconfigured(err) {
			c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, err.Error()))
			return
		}
		if TrainingSubmitConflict(err) {
			c.JSON(http.StatusConflict, openai.NewError(http.StatusConflict, err.Error()))
			return
		}
		c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
		return
	}

	// WHY after successful submit: exclusive must cover the whole async Wan job, not the
	// brief POST. Deferred (defer-*) jobs acquire on promote — holding while waiting for
	// idle would deadlock inference-first drain.
	if !res.Queued && videoExclusiveRequested(opts) {
		s.acquireVideoExclusiveGPU(c.Request.Context(), res.JobID)
	}

	video := openai.VideoFromSubmit(res.JobID, req.Model, cfg.Size, res.Queued, createdAt.Unix())
	c.JSON(http.StatusAccepted, video)
}

// errLtxLastFrame matches mlx-serve #260: do not silently drop last-frame pins.
var errLtxLastFrame = errors.New("ltx-mlx cannot honor last_frame_image: community CLI is first-frame --image only (no last-frame VAE). Use one still via keyframes[0] or first_frame_image")

func validateLtxMLXLastFrame(opts map[string]any, labels []string) error {
	if media.OptionString(opts, "last_frame_image") != "" {
		return errLtxLastFrame
	}
	if len(labels) > 1 {
		return errLtxLastFrame
	}
	return nil
}

func validateWanKeyframes(profile string, labels []string) error {
	if len(labels) == 0 {
		return nil
	}
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanDancerProfile(p) {
		return errors.New("keyframes are not supported for wan-dancer-14b; use options.reference_image and options.music")
	}
	if isWanAnimateFamilyProfile(p) {
		return errors.New("keyframes are not supported for wan animate profiles; use options.reference_image and options.driving_video")
	}
	if isWanA14BMLXProfile(p) || isWanA14BT2VCudaProfile(p) || isHunyuan15T2VCudaProfile(p) || isHunyuan15MLXProfile(p) {
		return fmt.Errorf("keyframes are not supported for %s (text-to-video)", profile)
	}
	if isWanA14BI2VProfile(p) {
		if len(labels) != 1 {
			return errors.New("wan2.2-i2v-a14b accepts a single keyframe still (or options.reference_image)")
		}
		return nil
	}
	if isHunyuan15I2VProfile(p) {
		if len(labels) != 1 {
			return errors.New("hunyuanvideo-1.5-i2v accepts a single keyframe still (or options.reference_image)")
		}
		return nil
	}
	if isWanTI2VProfile(p) {
		return nil
	}
	// WHY: wan2.1-t2v has no start-image path; keyframes would be silently ignored otherwise.
	return fmt.Errorf("keyframes require a TI2V profile (e.g. wan2.2-ti2v-5b); %q is text-to-video only", profile)
}

// isWanAnimateProfile is Wan2.2-Animate-14B (pose preprocess + generate.py animate-14B).
func isWanAnimateProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfile22Animate14B
}

// isWanAnimate2Profile is Wan2.2-Animate-2-14B CUDA (Wan-Animate-2 demo; no pose preprocess).
// The Darwin MLX tag is isWanAnimate2MLXProfile — keep it out of this matcher.
func isWanAnimate2Profile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanAnimate2MLXProfile(p) {
		return false
	}
	return p == wanProfile22Animate2_14B || strings.HasPrefix(p, "wan2.2-animate-2")
}

// isWanDancerProfile is Wan-Dancer-14B (music-to-dance; global then local torchrun).
func isWanDancerProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == wanProfileDancer14B || strings.HasPrefix(p, "wan-dancer")
}

// isWanAnimateFamilyProfile covers Animate-14B and Animate-2 (CUDA + MLX) media contracts.
func isWanAnimateFamilyProfile(profile string) bool {
	return isWanAnimateProfile(profile) || isWanAnimate2Profile(profile) || isWanAnimate2MLXProfile(profile)
}

func parseStrictWxH(size string) (w, h int, ok bool) {
	s := strings.ToLower(strings.TrimSpace(size))
	s = strings.ReplaceAll(s, "*", "x")
	parts := strings.Split(s, "x")
	if len(parts) != 2 {
		return 0, 0, false
	}
	wi, errW := strconv.Atoi(parts[0])
	hi, errH := strconv.Atoi(parts[1])
	if errW != nil || errH != nil || wi <= 0 || hi <= 0 {
		return 0, 0, false
	}
	return wi, hi, true
}

func validateWanAnimatePlan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan2.2-animate-14b; use options.reference_image and options.driving_video")
		}
	}
	mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode")))
	if mode == "" {
		mode = "animation"
	}
	if mode != "animation" && mode != "replacement" {
		return fmt.Errorf("options.animate_mode must be \"animation\" or \"replacement\" (got %q)", mode)
	}
	if cfg.Frames > 0 && cfg.Frames%4 != 1 {
		return fmt.Errorf("options.frames must be 4n+1 for animate (got %d; default 77)", cfg.Frames)
	}
	refert := 1
	if opts != nil {
		if v, ok := opts["refert_num"]; ok {
			refert = intFromAny(v, 1)
		}
	}
	if refert != 1 && refert != 5 {
		return fmt.Errorf("options.refert_num must be 1 or 5 (got %d)", refert)
	}
	if err := validateWanAnimateMaxSeconds(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan2.2-animate-14b requires CUDA; Darwin/Metal is not supported")
	}
	return nil
}

func validateWanAnimateMaxSeconds(opts map[string]any) error {
	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		return fmt.Errorf("options.max_seconds must be positive (got %d)", maxSec)
	}
	if maxSec > wanAnimateMaxSecondsCap {
		return fmt.Errorf("options.max_seconds must be <= %d (got %d); long driving clips pin the GPU for many 14B windows", wanAnimateMaxSecondsCap, maxSec)
	}
	return nil
}

func validateWanAnimate2Plan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan2.2-animate-2-14b; use options.reference_image and options.driving_video")
		}
		if mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode"))); mode != "" {
			return errors.New("options.animate_mode is not used for wan2.2-animate-2-14b")
		}
		if _, ok := opts["refert_num"]; ok {
			return errors.New("options.refert_num is not used for wan2.2-animate-2-14b")
		}
	}
	if err := validateWanAnimateMaxSeconds(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan2.2-animate-2-14b requires CUDA; Darwin/Metal is not supported")
	}
	w, h := parseWxH(cfg.Size)
	gpus, _ := wanAnimate2GPUInventory()
	return wanAnimate2SizeOK(gpus, w, h)
}

// wanAnimate2SizeOK enforces the published multi-GPU recipes (2×A800 ≤480p, 8×A800 @720p).
// Pure helper so tests cover it without Darwin short-circuiting validateWanAnimate2Plan.
func wanAnimate2SizeOK(gpus, w, h int) error {
	if gpus <= 0 {
		return nil // GPU presence/VRAM is admit (503); size gate needs a count
	}
	if gpus < wanAnimate2MinGPUs {
		return fmt.Errorf("wan2.2-animate-2-14b needs ≥%d GPUs (published 2×A800 @480p / 8×A800 @720p); got %d — a single card materializes the unsharded DiT", wanAnimate2MinGPUs, gpus)
	}
	area := w * h
	if gpus < wanAnimate2MinGPUs720p && area > wanAnimate2MaxArea2GPU {
		return fmt.Errorf("wan2.2-animate-2-14b with %d GPU(s) is limited to ≤832x480 (2×A800 480p recipe); got %dx%d — use 8+ GPUs for 720p or lower size", gpus, w, h)
	}
	return nil
}

func validateWanDancerPlan(cfg model.VideoGenerationConfig, opts map[string]any) error {
	if opts != nil {
		if _, ok := opts["keyframes"]; ok {
			return errors.New("keyframes are not supported for wan-dancer-14b; use options.reference_image and options.music")
		}
		if mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode"))); mode != "" {
			return errors.New("options.animate_mode is not used for wan-dancer-14b")
		}
		if _, ok := opts["refert_num"]; ok {
			return errors.New("options.refert_num is not used for wan-dancer-14b")
		}
		if _, ok := opts["driving_video"]; ok {
			return errors.New("options.driving_video is not used for wan-dancer-14b; use options.music")
		}
	}
	if err := validateWanDancerMaxSeconds(opts); err != nil {
		return err
	}
	if err := validateWanDancerDanceStyle(opts); err != nil {
		return err
	}
	if runtime.GOOS == "darwin" {
		return errors.New("wan-dancer-14b requires CUDA; Darwin/Metal is not supported")
	}
	// Exact world_size==8 is a client/config error (400); VRAM class is admit (503).
	gpus, _ := wanDancerGPUInventory()
	if gpus != wanDancerExactGPUs {
		return fmt.Errorf("wan-dancer-14b requires exactly %d CUDA GPUs (published 8×A800; global stage asserts world_size==8); got %d", wanDancerExactGPUs, gpus)
	}
	_ = cfg
	return nil
}

func validateWanDancerMaxSeconds(opts map[string]any) error {
	maxSec := wanDancerDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanDancerDefaultMaxSec)
		}
	}
	if maxSec < wanDancerMinSeconds {
		return fmt.Errorf("options.max_seconds must be ≥%d (one local window is 149 frames @ 30fps; got %d)", wanDancerMinSeconds, maxSec)
	}
	if maxSec > wanDancerMaxSecondsCap {
		return fmt.Errorf("options.max_seconds must be ≤%d (got %d)", wanDancerMaxSecondsCap, maxSec)
	}
	return nil
}

var wanDancerDanceStyles = map[string]struct{}{
	"kpop": {}, "chinese": {}, "street": {}, "tap": {}, "latin": {},
}

func validateWanDancerDanceStyle(opts map[string]any) error {
	style := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "dance_style")))
	if style == "" {
		return nil
	}
	if _, ok := wanDancerDanceStyles[style]; !ok {
		return fmt.Errorf("options.dance_style must be kpop, chinese, street, tap, or latin (got %q)", style)
	}
	return nil
}

func parseWxH(size string) (int, int) {
	s := strings.ToLower(strings.TrimSpace(size))
	s = strings.ReplaceAll(s, "*", "x")
	parts := strings.Split(s, "x")
	if len(parts) != 2 {
		return 720, 1280
	}
	w, errW := strconv.Atoi(parts[0])
	h, errH := strconv.Atoi(parts[1])
	if errW != nil || errH != nil || w <= 0 || h <= 0 {
		return 720, 1280
	}
	return w, h
}

// buildVideoJobPayload dispatches by video_generation backend.
func buildVideoJobPayload(backend string, cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string, opts map[string]any) (wanVideoJobPayload, error) {
	switch backend {
	case model.BackendWan:
		return buildWanVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir, opts)
	case model.BackendLTX:
		return buildLtxVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	case model.BackendH3:
		if isH3Wan2GPJob(vcfg) {
			return buildH3Wan2gpPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
		}
		return buildH3VideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
	case model.BackendHunyuan:
		return buildHunyuanVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	case model.BackendRIFE:
		return wanVideoJobPayload{}, errors.New("rife backend is not implemented yet")
	default:
		return wanVideoJobPayload{}, fmt.Errorf("unsupported video_generation backend %q", backend)
	}
}

// VideoGetHandler returns GET /v1/videos/:id job status.
func (s *Server) VideoGetHandler(c *gin.Context) {
	id := c.Param("id")

	if s.training != nil {
		raw, err := s.videoJobStatusJSON(c.Request.Context(), id)
		if err == nil {
			var wrap struct {
				Job json.RawMessage `json:"job"`
			}
			if err := json.Unmarshal(raw, &wrap); err != nil || len(wrap.Job) == 0 {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, "invalid job status"))
				return
			}

			video, err := openai.VideoFromTrainingJob(wrap.Job)
			if err != nil {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
				return
			}
			// Keep defer-* ids stable in responses when the client polled the deferred job id.
			if isDeferredTrainingJobID(id) {
				video.ID = id
			}
			if video.Status == "completed" {
				if path, _, err := completedVideoOutputFromJob(wrap.Job); err == nil {
					persistCompletedVideoArtifact(video, path)
				}
			}
			c.JSON(http.StatusOK, video)
			return
		}
		if !errors.Is(err, trainingworker.ErrJobNotFound) {
			c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
			return
		}
	}

	// Durable fallback: mp4 + sidecar under generated/ (survives queue eviction / OOM restart).
	if video, _, ok := videoFromDiskArtifact(id); ok {
		c.JSON(http.StatusOK, video)
		return
	}
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}
	c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, "video job not found"))
}

// VideoContentHandler streams GET /v1/videos/:id/content (video/mp4).
func (s *Server) VideoContentHandler(c *gin.Context) {
	id := c.Param("id")

	if s.training != nil {
		raw, err := s.videoJobStatusJSON(c.Request.Context(), id)
		if err == nil {
			var wrap struct {
				Job json.RawMessage `json:"job"`
			}
			if err := json.Unmarshal(raw, &wrap); err != nil || len(wrap.Job) == 0 {
				c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, "invalid job status"))
				return
			}

			path, statusCode, err := completedVideoOutputFromJob(wrap.Job)
			if err != nil {
				c.JSON(statusCode, openai.NewError(statusCode, err.Error()))
				return
			}

			safe, err := safeVideoArtifactPath(path)
			if err != nil {
				c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
				return
			}
			if video, err := openai.VideoFromTrainingJob(wrap.Job); err == nil {
				persistCompletedVideoArtifact(video, safe)
			}

			c.Header("Content-Type", "video/mp4")
			c.Header("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.mp4"`, id))
			c.File(safe)
			return
		}
		if !errors.Is(err, trainingworker.ErrJobNotFound) {
			c.JSON(http.StatusBadGateway, openai.NewError(http.StatusBadGateway, err.Error()))
			return
		}
	}

	if _, path, ok := videoFromDiskArtifact(id); ok {
		safe, err := safeVideoArtifactPath(path)
		if err != nil {
			c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
			return
		}
		c.Header("Content-Type", "video/mp4")
		c.Header("Content-Disposition", fmt.Sprintf(`attachment; filename="%s.mp4"`, id))
		c.File(safe)
		return
	}
	if s.training == nil {
		c.JSON(http.StatusServiceUnavailable, openai.NewError(http.StatusServiceUnavailable, s.gpuJobsUnavailable("video generation")))
		return
	}
	c.JSON(http.StatusNotFound, openai.NewError(http.StatusNotFound, "video job not found"))
}

// VideoDeleteHandler handles DELETE /v1/videos/:id — client ack after downloading content.
//
// Removes the durable mp4+json under generated/. Also best-effort cancels a still-pending
// training/defer job. Idempotent: already-gone artifacts return 204.
func (s *Server) VideoDeleteHandler(c *gin.Context) {
	id := strings.TrimSpace(c.Param("id"))
	if id == "" || strings.Contains(id, "..") || strings.ContainsAny(id, `/\`) {
		c.JSON(http.StatusBadRequest, openai.NewError(http.StatusBadRequest, "invalid video id"))
		return
	}

	// Best-effort: stop a queued/deferred job (running jobs cannot be cancelled mid-DiT).
	if s.training != nil {
		if isDeferredTrainingJobID(id) {
			_, _ = s.cancelDeferredTrainingJob(id)
		} else {
			_, _ = s.training.CancelTrainingJob(c.Request.Context(), id)
		}
	}
	s.releaseVideoExclusiveGPU(id)

	if err := deleteVideoArtifact(id); err != nil {
		c.JSON(http.StatusInternalServerError, openai.NewError(http.StatusInternalServerError, err.Error()))
		return
	}
	c.Status(http.StatusNoContent)
}

func (s *Server) videoJobStatusJSON(ctx context.Context, id string) ([]byte, error) {
	if isDeferredTrainingJobID(id) {
		return s.deferredTrainingJobStatusJSON(ctx, id)
	}
	if s == nil || s.training == nil {
		return nil, errors.New("training client unavailable")
	}
	b, err := s.training.JobTrainingStatusJSON(ctx, id)
	if err != nil {
		return nil, err
	}
	return b, nil
}

func resolveVideoGenerationConfig(m *Model, req openai.VideoCreateRequest) (model.VideoGenerationConfig, error) {
	if m == nil || m.Config.VideoGeneration == nil {
		return model.VideoGenerationConfig{}, errors.New("model manifest missing video_generation config")
	}
	cfg := *m.Config.VideoGeneration
	if cfg.Profile == "" {
		return model.VideoGenerationConfig{}, errors.New("video_generation.profile is required")
	}
	manifestFrames := cfg.Frames

	if req.Size != "" {
		cfg.Size = req.Size
	}
	if req.Options != nil {
		if v, ok := req.Options["frames"]; ok {
			cfg.Frames = intFromAny(v, cfg.Frames)
		}
		if v, ok := req.Options["steps"]; ok {
			cfg.Steps = intFromAny(v, cfg.Steps)
		}
		if v, ok := req.Options["layers"]; ok {
			cfg.DitLayers = intFromAny(v, cfg.DitLayers)
		}
	}
	cfg.Frames = clampWanFrames(cfg, cfg.Frames, manifestFrames)
	applyHunyuan15Defaults(&cfg)
	applyWanA14BDefaults(&cfg)
	applyWanAnimate2MLXDefaults(&cfg)
	if isLtxProfile(cfg.Profile) {
		cfg.Frames = clampLtxFrames(cfg, cfg.Frames, manifestFrames)
	}
	if isH3VideoCliProfile(cfg.Profile) {
		cfg.Frames = h3TinyFrames
		if isH3Canvas768(cfg.Profile) {
			cfg.Size = h3768Size
		} else {
			cfg.Size = h3TinySize
		}
		if cfg.DitLayers <= 0 {
			cfg.DitLayers = h3DefaultDitLayers
		}
		if cfg.DitLayers > h3MaxDitLayers {
			cfg.DitLayers = h3MaxDitLayers
		}
	}
	if cfg.Frames <= 0 {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Frames = ltxMlx13BDefaultFrames
		} else if isLtx25Profile(cfg.Profile) {
			cfg.Frames = ltx25DefaultFrames
		} else if isLtxProfile(cfg.Profile) {
			cfg.Frames = ltx16gDefaultFrames
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Frames = h3Wan2GPDefaultFrames
		} else if isH3VideoCliProfile(cfg.Profile) {
			cfg.Frames = h3TinyFrames
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Frames = 149
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Frames = 81
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Frames = 77
		} else {
			cfg.Frames = 49
		}
	}
	if cfg.Steps <= 0 {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Steps = ltxMlx13BDefaultSteps
		} else if isLtxMLXProfile(cfg.Profile) {
			cfg.Steps = ltxMlxDefaultSteps
		} else if isLtxProfile(cfg.Profile) {
			if isLtx25Profile(cfg.Profile) {
				cfg.Steps = ltx25DefaultSteps
			} else if isLtx2BProfile(cfg.Profile) {
				cfg.Steps = ltx2bDefaultSteps
			} else {
				cfg.Steps = 6
			}
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Steps = h3Wan2GPDefaultSteps
		} else if isH3VideoCliProfile(cfg.Profile) {
			if isH3Canvas768(cfg.Profile) {
				cfg.Steps = h3768DefaultSteps
			} else {
				cfg.Steps = h3TinyDefaultSteps
			}
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Steps = wanDancerGlobalSteps
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Steps = 40
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Steps = 20
		} else {
			cfg.Steps = 25
		}
	}
	if cfg.Size == "" {
		if isLtxMLX13BProfile(cfg.Profile) {
			cfg.Size = ltxMlx13BDefaultSize
		} else if isLtxMLXProfile(cfg.Profile) {
			cfg.Size = ltxMlxDefaultSize
		} else if isLtxProfile(cfg.Profile) {
			if isLtx25Profile(cfg.Profile) {
				cfg.Size = ltx25DefaultSize
			} else if isLtx2BProfile(cfg.Profile) {
				cfg.Size = ltx2bDefaultSize
			} else {
				cfg.Size = "768x512"
			}
		} else if isH3Wan2GPProfile(cfg.Profile) {
			cfg.Size = h3Wan2GPDefaultSize
		} else if isH3VideoCliProfile(cfg.Profile) {
			if isH3Canvas768(cfg.Profile) {
				cfg.Size = h3768Size
			} else {
				cfg.Size = h3TinySize
			}
		} else if isWanDancerProfile(cfg.Profile) {
			cfg.Size = "720x1280"
		} else if isWanAnimate2Profile(cfg.Profile) {
			cfg.Size = "720x1280"
		} else if isWanAnimateProfile(cfg.Profile) {
			cfg.Size = "1280x720"
		} else {
			cfg.Size = "832x480"
		}
	}
	applyWan16gVRAMDefaults(&cfg)
	return cfg, nil
}

// applyWan16gVRAMDefaults forces T5-on-CPU and weight offload on 16g GPUs.
// Without t5_cpu, Wan moves T5-XXL to CUDA after loading DiT and OOMs on ~16GB cards.
func applyWan16gVRAMDefaults(cfg *model.VideoGenerationConfig) {
	if cfg.VRAMTier != "16g" {
		return
	}
	if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(cfg.Profile)), "wan") {
		return
	}
	cfg.T5CPU = true
	cfg.OffloadModel = true
}

// wanForceSDPA selects PyTorch SDPA over flash_attn kernels. Source-built flash_attn on
// SM120 (5080) can abort at runtime; SDPA is slower but stable on 16g consumer GPUs.
func wanForceSDPA(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_FORCE_SDPA")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" {
		return "1"
	}
	return "0"
}

// wanUnloadT5 releases T5-XXL from host RAM after prompt encode (~11G). Default on for 16g tier
// and for Animate-14B (24g DiT-on-GPU still needs host headroom for pose/ONNX).
func wanUnloadT5(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_UNLOAD_T5")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" || isWanAnimateProfile(cfg.Profile) {
		return "1"
	}
	return "0"
}

// wanVAECPU selects VAE device. Prefer GPU under mmgp (see wanVAECPUResolved / planWanHost).
func wanVAECPU(cfg model.VideoGenerationConfig) string {
	return wanVAECPUResolved(cfg, wanMMGP(cfg) == "1")
}

// wanMMGP enables mmgp layer/budget offload (WanGP). Default on for 16g TI2V — stock
// offload_model still does a full DiT model.to(cuda) (~10 GiB) and OOMs on 16 GB cards.
func wanMMGP(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" && isWanTI2VProfile(cfg.Profile) {
		return "1"
	}
	return "0"
}

// wanMMGPProfile selects mmgp profile 1–5. Default 5 (VerylowRAM_LowVRAM) for ~24 GiB host RAM.
func wanMMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP_PROFILE")); v != "" {
		return v
	}
	if wanMMGP(cfg) == "1" {
		return "5"
	}
	return ""
}

// wanMMGPQuantize turns on mmgp on-the-fly int8 transformer quant. Default off (bf16 quality).
func wanMMGPQuantize(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_MMGP_QUANTIZE")); v != "" {
		return v
	}
	return "0"
}

func stillNamesInDir(dir string) []string {
	if dir == "" {
		return nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}
	names := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() {
			names = append(names, e.Name())
		}
	}
	sort.Strings(names)
	return names
}

func firstStillInDir(dir string) string {
	names := stillNamesInDir(dir)
	if len(names) == 0 {
		return ""
	}
	return filepath.Join(dir, names[0])
}

func lastStillInDir(dir string) string {
	names := stillNamesInDir(dir)
	if len(names) == 0 {
		return ""
	}
	return filepath.Join(dir, names[len(names)-1])
}

func isWanTI2VProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isWanAnimateFamilyProfile(p) {
		return false
	}
	return p == wanProfile22TI2V5B || (strings.HasPrefix(p, "wan") && strings.Contains(p, "ti2v"))
}

func isLtxProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == ltxProfile13BDistill || p == ltxProfile2BDistill || strings.HasPrefix(p, "ltxv") || strings.HasPrefix(p, "ltx")
}

func isLtxMLXProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if p == ltxProfile2BMlx || p == ltxProfile13BMlx {
		return true
	}
	// "mlx" alone also matches Wan A14B and Hunyuan MLX tags.
	return strings.HasPrefix(p, "ltx") && strings.Contains(p, "mlx")
}

func isLtxMLX13BProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if !isLtxMLXProfile(p) {
		return false
	}
	return p == ltxProfile13BMlx || strings.Contains(p, "-13b") || strings.Contains(p, "_13b")
}

func isLtxMLXJob(vcfg model.VideoGenerationConfig) bool {
	if strings.EqualFold(strings.TrimSpace(vcfg.Runner), "ltx-mlx") {
		return true
	}
	return isLtxMLXProfile(vcfg.Profile)
}

// errLtxMLXUnsupportedPlatform is nil on Darwin; elsewhere Apple MLX / ltx-mlx cannot run.
func errLtxMLXUnsupportedPlatform() error {
	if runtime.GOOS == "darwin" {
		return nil
	}
	return fmt.Errorf(
		"ltx-mlx runner is not supported on this platform (%s/%s); Apple MLX requires macOS — use Wan2GP/CUDA tags ltxv-2b-distilled:lab or ltxv-13b-distilled:16g (do not run install_ltx_mlx.sh here)",
		runtime.GOOS, runtime.GOARCH,
	)
}

func isLtx25Profile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	if isLtxMLXProfile(p) {
		return false
	}
	return p == ltxProfile25Distill ||
		strings.HasPrefix(p, "ltx2.5") ||
		strings.HasPrefix(p, "ltx2_25")
}

func isLtx2BProfile(profile string) bool {
	if isLtxMLXProfile(profile) || isLtx25Profile(profile) {
		return false
	}
	p := strings.ToLower(strings.TrimSpace(profile))
	// LTXV 2B only — must not match ltx2* (LTX-2.x) via bare "2b" substring.
	return p == ltxProfile2BDistill || strings.HasPrefix(p, "ltxv-2b") || strings.Contains(p, "ltxv_2b") || strings.Contains(p, "ltxv-2b")
}

func isH3Profile(profile string) bool {
	return isH3VideoCliProfile(profile) || isH3Wan2GPProfile(profile)
}

func isH3VideoCliProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileTinyT2VA || p == h3Profile768T2VA
}

func isH3Wan2GPProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileFL2VAFull || p == h3ProfileFL2VAPruned || strings.HasPrefix(p, "h3-fl2va")
}

func isH3Wan2GPJob(vcfg model.VideoGenerationConfig) bool {
	if strings.EqualFold(strings.TrimSpace(vcfg.Runner), h3RunnerWan2GP) {
		return true
	}
	return isH3Wan2GPProfile(vcfg.Profile)
}

func isH3Canvas768(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3Profile768T2VA || (strings.HasPrefix(p, "h3-") && strings.Contains(p, "768") && !isH3Wan2GPProfile(p))
}

// clampLtxFrames: LTXV wants frames = 17 + 8*k (handler frames_minimum/steps). Cap 16g.
// LTX-2.5 uses the same 8k+1 cadence; allow longer clips on non-16g (astra 2×4090).
func clampLtxFrames(cfg model.VideoGenerationConfig, frames, manifestFrames int) int {
	if frames <= 0 {
		return frames
	}
	max := 41 // ~1.3s @ 30fps class for 16g first slice
	if isLtx25Profile(cfg.Profile) {
		max = 97
		if cfg.VRAMTier != "16g" {
			max = 241 // Wan2GP LTX-2.5 sample length
		}
	} else if cfg.VRAMTier != "16g" {
		max = 97
	}
	if manifestFrames > max {
		max = manifestFrames
	}
	if frames > max {
		frames = max
	}
	// Snap down to LTXV / LTX-2 legal length: 17 + 8*k (also 1 + 8*k family)
	if frames < 17 {
		return 17
	}
	return 17 + ((frames-17)/8)*8
}

// clampWanFrames caps Wan 16g requests. Hunyuan, LTX, and H3 keep their own caps:
// a non-Wan profile with vram_tier 16g must not inherit Wan's 49-frame ceiling.
func clampWanFrames(cfg model.VideoGenerationConfig, frames, manifestFrames int) int {
	if frames <= 0 {
		return frames
	}
	if !strings.HasPrefix(strings.ToLower(strings.TrimSpace(cfg.Profile)), "wan") {
		return frames
	}
	if cfg.VRAMTier != "16g" {
		return frames
	}
	max := wan16gDefaultMaxFrames(cfg.Profile)
	if manifestFrames > max {
		max = manifestFrames
	}
	if frames > max {
		return max
	}
	return frames
}

func wan16gDefaultMaxFrames(profile string) int {
	if profile == wanProfile22TI2V5B || isWanA14BCudaProfile(profile) {
		return wan22MaxFrames16g
	}
	return 49
}

func intFromAny(v any, def int) int {
	switch t := v.(type) {
	case float64:
		return int(t)
	case int:
		return t
	case int64:
		return int(t)
	case json.Number:
		n, _ := t.Int64()
		return int(n)
	case string:
		n, err := strconv.Atoi(t)
		if err != nil {
			return def
		}
		return n
	default:
		return def
	}
}

func floatFromAny(v any, def float64) float64 {
	switch t := v.(type) {
	case float64:
		return t
	case float32:
		return float64(t)
	case int:
		return float64(t)
	case int64:
		return float64(t)
	case json.Number:
		n, err := t.Float64()
		if err != nil {
			return def
		}
		return n
	case string:
		n, err := strconv.ParseFloat(t, 64)
		if err != nil {
			return def
		}
		return n
	default:
		return def
	}
}

func int64FromAny(v any) int64 {
	switch t := v.(type) {
	case float64:
		return int64(t)
	case int:
		return int64(t)
	case int64:
		return t
	case json.Number:
		n, _ := t.Int64()
		return n
	case string:
		n, _ := strconv.ParseInt(t, 10, 64)
		return n
	default:
		return 0
	}
}

// wanVideoJobMeta reads model/size metadata stored on run_script payloads (defer queue polling).
func wanVideoJobMeta(payload json.RawMessage) (modelName, size string) {
	var p struct {
		VideoModel string `json:"video_model"`
		VideoSize  string `json:"video_size"`
	}
	if err := json.Unmarshal(payload, &p); err != nil {
		return "", ""
	}
	return p.VideoModel, p.VideoSize
}

// buildWanVideoPayload turns a manifest + request into run_script data.
// {job_id} in output paths is expanded in Python when the job starts—Go does not know the id yet.
// PythonBin/WAN_* point at the Wan venv because the embedded training interpreter lacks Wan deps.
func buildWanVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string, opts map[string]any) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}

	// A14B / Animate-2 MLX never go through video-cli --family wan or CUDA generate.py.
	if isWanA14BMLXProfile(vcfg.Profile) {
		return buildWanA14BMLXPayload(cfg, vcfg, modelName, prompt, seed, submittedAt)
	}
	if isWanAnimate2MLXProfile(vcfg.Profile) {
		return buildWanAnimate2MLXPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir, opts)
	}
	if isWanA14BCudaProfile(vcfg.Profile) {
		return buildWanA14BCudaPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	}

	repo, err := trainingworker.RepoRoot()
	if err != nil || repo == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}

	scriptPath := filepath.Join(repo, "scripts", "video", "wan_video_generate.py")
	wanCLI := strings.TrimSpace(envconfig.Var("ZEROLLAMA_VIDEO_CLI"))
	if wanCLI == "" {
		wanCLI = strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_CLI"))
	}
	if wanCLI == "" {
		wanCLI = expandUserPath(modality.PathFor(cfg, "video_cli"))
	}
	if wanCLI == "" {
		wanCLI = expandUserPath(modality.PathFor(cfg, "wan_cli"))
	}
	useWanC := wanCLI != ""
	if useWanC {
		if st, err := os.Stat(wanCLI); err != nil || st.IsDir() {
			return wanVideoJobPayload{}, fmt.Errorf("ZEROLLAMA_VIDEO_CLI / ZEROLLAMA_WAN_CLI / backend_paths.video_cli|wan_cli not found: %s", wanCLI)
		}
		scriptPath = filepath.Join(repo, "scripts", "video", "wan_c_generate.py")
		if _, err := os.Stat(scriptPath); err != nil {
			return wanVideoJobPayload{}, fmt.Errorf("video-c wrapper script not found at %s", scriptPath)
		}
	} else if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("wan wrapper script not found at %s", scriptPath)
	}

	animate2 := isWanAnimate2Profile(vcfg.Profile)
	dancer := isWanDancerProfile(vcfg.Profile)
	var wanRepo, wanCkpt, wanVenv string
	switch {
	case dancer:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_dancer_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_dancer_ckpt"))
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_dancer_venv"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_dancer_repo and backend_paths.wan_dancer_ckpt are required")
		}
		if wanVenv == "" {
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv-dancer")
		}
	case animate2:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_animate2_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_animate2_ckpt"))
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_animate2_venv"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_animate2_repo and backend_paths.wan_animate2_ckpt are required")
		}
		if wanVenv == "" {
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv-animate2")
		}
	default:
		wanRepo = expandUserPath(modality.PathFor(cfg, "wan_repo"))
		wanCkpt = expandUserPath(modality.PathFor(cfg, "wan_ckpt_dir"))
		if wanRepo == "" || wanCkpt == "" {
			return wanVideoJobPayload{}, errors.New("backend_paths.wan_repo and backend_paths.wan_ckpt_dir are required")
		}
		wanVenv = expandUserPath(modality.PathFor(cfg, "wan_venv"))
		if wanVenv == "" {
			// install_wan_video.sh uses $WAN_ROOT/venv with repos under $WAN_ROOT/Wan2.1
			wanVenv = filepath.Join(filepath.Dir(wanRepo), "venv")
		}
	}
	if st, err := os.Stat(wanCkpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan checkpoint dir missing at %s — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", wanCkpt, wanInstallProfile(vcfg.Profile))
	}
	if !wanCkptLooksPopulated(wanCkpt) {
		return wanVideoJobPayload{}, fmt.Errorf("Wan checkpoint dir at %s has no weight files (.pth/.safetensors) — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", wanCkpt, wanInstallProfile(vcfg.Profile))
	}
	pythonBin := filepath.Join(wanVenv, "bin", "python3")
	if !useWanC {
		if _, err := os.Stat(pythonBin); err != nil {
			return wanVideoJobPayload{}, fmt.Errorf("Wan venv python missing at %s — reinstall with: ./scripts/video/install_wan_video.sh --profile %s", pythonBin, wanInstallProfile(vcfg.Profile))
		}
	} else {
		// wan_c_generate.sh is bash; training run_script still needs a python_bin field — use system python3.
		if p, err := exec.LookPath("python3"); err == nil {
			pythonBin = p
		} else {
			pythonBin = "/usr/bin/python3"
		}
	}

	outputPath := videoArtifactPath("{job_id}")

	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = defaultWanTimeout(vcfg.Profile)
	}

	hostPlan := planWanHost(vcfg)
	env := map[string]string{
		"WAN_PROFILE":            vcfg.Profile,
		"WAN_REPO":               wanRepo,
		"WAN_CKPT_DIR":           wanCkpt,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               vcfg.Size,
		"WAN_FRAMES":             strconv.Itoa(vcfg.Frames),
		"WAN_STEPS":              strconv.Itoa(vcfg.Steps),
		"WAN_OFFLOAD_MODEL":      strconv.FormatBool(vcfg.OffloadModel),
		"WAN_T5_CPU":             strconv.FormatBool(vcfg.T5CPU),
		"WAN_FORCE_SDPA":         wanForceSDPA(vcfg),
		"WAN_UNLOAD_T5":          wanUnloadT5(vcfg),
		"WAN_MMGP":               wanMMGP(vcfg),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_VENV":               wanVenv,
		"WAN_PYTHON":             pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		// Generic VIDEO_* aliases so future runners (RIFE) share the same contract.
		"VIDEO_OUTPUT_PATH": outputPath,
		"VIDEO_FRAMES":      strconv.Itoa(vcfg.Frames),
		"VIDEO_SIZE":        vcfg.Size,
	}
	applyWanHostPlanEnv(env, hostPlan)
	if useWanC {
		applyWanCJobEnv(env, cfg, wanCLI)
	}
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if profile := wanMMGPProfile(vcfg); profile != "" {
		env["WAN_MMGP_PROFILE"] = profile
	}
	if q := wanMMGPQuantize(vcfg); q != "" {
		env["WAN_MMGP_QUANTIZE"] = q
	}
	if gguf := expandUserPath(modality.PathFor(cfg, "wan_gguf_path")); gguf != "" {
		env["WAN_GGUF_PATH"] = gguf
	}
	if strings.HasPrefix(strings.ToLower(vcfg.Profile), "wan2.2") && !animate2 && !dancer {
		env["WAN_CONVERT_MODEL_DTYPE"] = "true"
	}
	switch {
	case dancer:
		applyWanDancerJobEnv(env, vcfg, opts, keyframeDir)
	case animate2:
		applyWanAnimate2JobEnv(env, vcfg, opts, keyframeDir)
	case isWanAnimateProfile(vcfg.Profile):
		applyWanAnimateJobEnv(env, opts, keyframeDir)
	case keyframeDir != "":
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["WAN_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["WAN_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
	}

	payload := wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   vcfg.Size,
	}
	return payload, nil
}

// applyWanDancerJobEnv sets env for Wan-Dancer-14B (music-to-dance; global then local torchrun).
// Materialize order is 000=reference image, 001=music. Prompt is the dance caption.
func applyWanDancerJobEnv(env map[string]string, vcfg model.VideoGenerationConfig, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_MMGP"] = "0"
	env["WAN_UNLOAD_T5"] = "0"
	env["WAN_FORCE_SDPA"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")
	delete(env, "WAN_ANIMATE_MODE")
	delete(env, "WAN_REFERT_NUM")
	delete(env, "WAN_DRIVING_VIDEO")
	delete(env, "VIDEO_DRIVING_VIDEO")

	// Global stage uses steps from the request/manifest (default 48); local is fixed at 24.
	steps := vcfg.Steps
	if steps <= 0 {
		steps = wanDancerGlobalSteps
	}
	env["WAN_STEPS"] = strconv.Itoa(steps)
	env["WAN_DANCER_GLOBAL_STEPS"] = strconv.Itoa(steps)
	env["WAN_DANCER_LOCAL_STEPS"] = strconv.Itoa(wanDancerLocalSteps)
	env["WAN_CFG_SCALE"] = strconv.Itoa(wanDancerCfgScale)
	env["WAN_FRAMES"] = "149"
	// API size is width×height; upstream CLI takes --width/--height (portrait 720×1280 → w=720 h=1280).
	w, h := parseWxH(vcfg.Size)
	if w <= 0 || h <= 0 {
		w, h = 720, 1280
	}
	env["WAN_WIDTH"] = strconv.Itoa(w)
	env["WAN_HEIGHT"] = strconv.Itoa(h)
	env["WAN_SIZE"] = fmt.Sprintf("%dx%d", w, h)

	maxSec := wanDancerDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanDancerDefaultMaxSec)
		}
	}
	if maxSec < wanDancerMinSeconds {
		maxSec = wanDancerMinSeconds
	}
	if maxSec > wanDancerMaxSecondsCap {
		maxSec = wanDancerMaxSecondsCap
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	style := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "dance_style")))
	if style != "" {
		env["WAN_DANCE_STYLE"] = style
	}

	// Seed defaults to 0 — upstream CLI marks --seed required.
	if _, ok := env["WAN_SEED"]; !ok {
		env["WAN_SEED"] = "0"
		env["VIDEO_SEED"] = "0"
	}

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
		env["WAN_IMAGE"] = refer
		env["VIDEO_IMAGE"] = refer
	}
	if music := stagedFileWithPrefix(stagingDir, "001"); music != "" {
		env["WAN_MUSIC"] = music
		env["VIDEO_MUSIC"] = music
	}
}

// applyWanAnimate2JobEnv sets env for Wan2.2-Animate-2-14B (demo CLI; no pose preprocess).
// Materialize order is 000=reference image, 001=driving video. Prompt is the appearance caption.
func applyWanAnimate2JobEnv(env map[string]string, vcfg model.VideoGenerationConfig, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_MMGP"] = "0"
	env["WAN_UNLOAD_T5"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")
	delete(env, "WAN_ANIMATE_MODE")
	delete(env, "WAN_REFERT_NUM")

	w, h := parseWxH(vcfg.Size)
	env["WAN_WIDTH"] = strconv.Itoa(w)
	env["WAN_HEIGHT"] = strconv.Itoa(h)
	env["WAN_CLIP_LEN"] = strconv.Itoa(vcfg.Frames)
	env["WAN_STEPS"] = strconv.Itoa(vcfg.Steps)

	fps := wanAnimate2DefaultFPS
	if opts != nil {
		if v, ok := opts["fps"]; ok {
			fps = intFromAny(v, wanAnimate2DefaultFPS)
		}
	}
	if fps <= 0 {
		fps = wanAnimate2DefaultFPS
	}
	env["WAN_FPS"] = strconv.Itoa(fps)

	guide := wanAnimate2DefaultGuide
	if opts != nil {
		if v, ok := opts["sample_guide_scale"]; ok {
			guide = floatFromAny(v, wanAnimate2DefaultGuide)
		} else if v, ok := opts["guide_scale"]; ok {
			guide = floatFromAny(v, wanAnimate2DefaultGuide)
		}
	}
	env["WAN_SAMPLE_GUIDE_SCALE"] = strconv.FormatFloat(guide, 'f', -1, 64)

	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		maxSec = wanAnimateDefaultMaxSec
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
	}
	if driving := stagedFileWithPrefix(stagingDir, "001"); driving != "" {
		env["WAN_DRIVING_VIDEO"] = driving
		env["VIDEO_DRIVING_VIDEO"] = driving
	}
}

// applyWanAnimateJobEnv sets env for Wan2.2-Animate-14B (character still + driving video).
// Materialize order is 000=reference image, 001=driving video.
func applyWanAnimateJobEnv(env map[string]string, opts map[string]any, stagingDir string) {
	env["WAN_VAE_CPU"] = "0"
	env["WAN_ALLOW_GPU_VAE"] = "1"
	env["WAN_UNLOAD_T5"] = "1"
	env["WAN_MMGP"] = "0"
	delete(env, "WAN_MMGP_PROFILE")
	delete(env, "WAN_MMGP_QUANTIZE")

	mode := strings.ToLower(strings.TrimSpace(media.OptionString(opts, "animate_mode")))
	if mode == "" {
		mode = "animation"
	}
	env["WAN_ANIMATE_MODE"] = mode

	refert := 1
	if opts != nil {
		if v, ok := opts["refert_num"]; ok {
			refert = intFromAny(v, 1)
		}
	}
	env["WAN_REFERT_NUM"] = strconv.Itoa(refert)

	fps := wanAnimateDefaultFPS
	if opts != nil {
		if v, ok := opts["fps"]; ok {
			fps = intFromAny(v, wanAnimateDefaultFPS)
		}
	}
	if fps <= 0 {
		fps = wanAnimateDefaultFPS
	}
	env["WAN_FPS"] = strconv.Itoa(fps)

	maxSec := wanAnimateDefaultMaxSec
	if opts != nil {
		if v, ok := opts["max_seconds"]; ok {
			maxSec = intFromAny(v, wanAnimateDefaultMaxSec)
		}
	}
	if maxSec <= 0 {
		maxSec = wanAnimateDefaultMaxSec
	}
	env["WAN_MAX_SECONDS"] = strconv.Itoa(maxSec)

	if stagingDir == "" {
		return
	}
	env["VIDEO_KEYFRAME_DIR"] = stagingDir
	env["WAN_KEYFRAME_DIR"] = stagingDir
	env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
	if refer := stagedFileWithPrefix(stagingDir, "000"); refer != "" {
		env["WAN_REFER_IMAGE"] = refer
		env["VIDEO_REFER_IMAGE"] = refer
	}
	if driving := stagedFileWithPrefix(stagingDir, "001"); driving != "" {
		env["WAN_DRIVING_VIDEO"] = driving
		env["VIDEO_DRIVING_VIDEO"] = driving
	}
}

func stagedFileWithPrefix(dir, prefix string) string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return ""
	}
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := e.Name()
		if strings.HasPrefix(name, prefix+".") || name == prefix {
			return filepath.Join(dir, name)
		}
	}
	return ""
}

// applyWanCJobEnv points the training run_script at video-cli --family wan.
// Darwin defaults to host UMA kernels so /v1/videos works without uma_daemon.
func applyWanCJobEnv(env map[string]string, cfg model.ConfigV2, wanCLI string) {
	env["WAN_CLI"] = wanCLI
	env["VIDEO_CLI"] = wanCLI
	env["VIDEO_FAMILY"] = "wan"
	if v := expandUserPath(modality.PathFor(cfg, "wan_c_vocab")); v != "" {
		env["WAN_C_VOCAB"] = v
	} else if v := strings.TrimSpace(envconfig.Var("WAN_C_VOCAB")); v != "" {
		env["WAN_C_VOCAB"] = expandUserPath(v)
	}
	if v := strings.TrimSpace(envconfig.Var("UMA_SOCK")); v != "" {
		env["UMA_SOCK"] = v
	}
	if v := strings.TrimSpace(envconfig.Var("UMA_WAN_LOCAL")); v != "" {
		env["UMA_WAN_LOCAL"] = v
		return
	}
	if runtime.GOOS == "darwin" && strings.TrimSpace(env["UMA_SOCK"]) == "" {
		env["UMA_WAN_LOCAL"] = "1"
	}
}

// buildLtxVideoPayload turns a manifest + request into run_script data for Wan2GP LTXV.
func buildLtxVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}

	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}

	if isLtxMLXJob(vcfg) {
		return buildLtxMlxVideoPayload(cfg, vcfg, modelName, prompt, seed, submittedAt, keyframeDir)
	}

	scriptPath := filepath.Join(repoRoot, "scripts", "video", "ltx_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx wrapper script not found at %s", scriptPath)
	}

	wan2gpRepo := expandUserPath(modality.PathFor(cfg, "wan2gp_repo"))
	wan2gpCkpt := expandUserPath(modality.PathFor(cfg, "wan2gp_ckpt_dir"))
	if wan2gpRepo == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.wan2gp_repo is required")
	}
	if wan2gpCkpt == "" {
		wan2gpCkpt = filepath.Join(wan2gpRepo, "ckpts")
	}
	if st, err := os.Stat(wan2gpRepo); err != nil || !st.IsDir() {
		hint := "./scripts/video/install_ltx_wan2gp.sh"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP repo missing at %s — clone sibling or run %s", wan2gpRepo, hint)
	}
	if st, err := os.Stat(wan2gpCkpt); err != nil || !st.IsDir() {
		hint := "./scripts/video/install_ltx_wan2gp.sh --weights-only"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --weights-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP checkpoint dir missing at %s — run %s", wan2gpCkpt, hint)
	}
	if !ltxCkptLooksPopulated(wan2gpCkpt, vcfg.Profile) {
		hint := "./scripts/video/install_ltx_wan2gp.sh --weights-only"
		family := "LTXV"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --weights-only"
			family = "LTX-2.5"
		} else if isLtx2BProfile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx_wan2gp.sh --2b-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("%s weights missing under %s — run %s", family, wan2gpCkpt, hint)
	}

	wan2gpVenv := expandUserPath(modality.PathFor(cfg, "wan2gp_venv"))
	if wan2gpVenv == "" {
		wan2gpVenv = filepath.Join(filepath.Dir(wan2gpCkpt), "venv")
		if filepath.Base(wan2gpCkpt) != "ckpts" {
			wan2gpVenv = filepath.Join(expandUserPath("~/.zerollama/third_party/wan2gp"), "venv")
		}
	}
	pythonBin := filepath.Join(wan2gpVenv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		hint := "./scripts/video/install_ltx_wan2gp.sh --venv-only"
		if isLtx25Profile(vcfg.Profile) {
			hint = "./scripts/video/install_ltx2_wan2gp.sh --venv-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP venv python missing at %s — run %s", pythonBin, hint)
	}

	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		switch {
		case isLtx25Profile(vcfg.Profile):
			timeout = ltx25TimeoutSec
		case isLtx2BProfile(vcfg.Profile):
			timeout = 900
		default:
			timeout = ltxDefaultTimeoutSec
		}
	}

	modelType := ltxWan2GPModelType(vcfg.Profile)
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MODEL_TYPE")); v != "" {
		modelType = v
	}

	env := map[string]string{
		"LTX_PROFILE":            vcfg.Profile,
		"LTX_MODEL_TYPE":         modelType,
		"LTX_PROMPT":             prompt,
		"LTX_SIZE":               vcfg.Size,
		"VIDEO_SIZE":             vcfg.Size,
		"VIDEO_MODEL":            modelName,
		"LTX_FRAMES":             strconv.Itoa(vcfg.Frames),
		"LTX_STEPS":              strconv.Itoa(vcfg.Steps),
		"LTX_OUTPUT_PATH":        outputPath,
		"LTX_MMGP_PROFILE":       ltxMMGPProfile(vcfg),
		"LTX_ATTENTION":          "sdpa",
		"WAN2GP_REPO":            wan2gpRepo,
		"WAN2GP_CKPT_DIR":        wan2gpCkpt,
		"WAN2GP_VENV":            wan2gpVenv,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(vcfg.Frames),
	}
	if isLtx25Profile(vcfg.Profile) {
		env["LTX_FPS"] = "24"
		env["LTX_VRAM_NEED_MIB"] = "18000"
	} else if isLtx2BProfile(vcfg.Profile) {
		env["LTX_VRAM_NEED_MIB"] = "8000"
	} else {
		env["LTX_VRAM_NEED_MIB"] = "14000"
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_DRY_RUN")); dry != "" {
		env["LTX_DRY_RUN"] = dry
	}
	if seed != nil {
		env["LTX_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	// LTX-2.5 control: stage keyframes → image_start / image_end via VIDEO_KEYFRAME_DIR.
	if keyframeDir != "" && isLtx25Profile(vcfg.Profile) {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["LTX_IMAGE_START"] = first
			env["LTX_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
		if last := lastStillInDir(keyframeDir); last != "" && last != env["LTX_IMAGE_START"] {
			env["LTX_IMAGE_END"] = last
		}
	}

	return wanVideoJobPayload{
		ScriptPath: scriptPath,
		PythonBin:  pythonBin,
		// WHY Wan2GP repo cwd: shared.api creates loras/<family> relative to process root;
		// /opt/zerollama is wrong and a root-owned wan2gp/loras tree fails at loading_model (~27%).
		WorkingDir:  wan2gpRepo,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   vcfg.Size,
	}, nil
}

func buildLtxMlxVideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time, keyframeDir string) (wanVideoJobPayload, error) {
	if err := errLtxMLXUnsupportedPlatform(); err != nil {
		return wanVideoJobPayload{}, err
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "ltx_mlx_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx wrapper not found at %s", scriptPath)
	}
	modelDir := expandUserPath(modality.PathFor(cfg, "ltx_mlx_model_dir"))
	if modelDir == "" {
		modelDir = expandUserPath("~/.zerollama/third_party/ltx-mlx/models/LTX")
	}
	if st, err := os.Stat(modelDir); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx model dir missing at %s — run ./scripts/video/install_ltx_mlx.sh", modelDir)
	}
	need13B := isLtxMLX13BProfile(vcfg.Profile)
	if !ltxMlxModelDirLooksPopulated(modelDir) {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx weights missing under %s — run ./scripts/video/install_ltx_mlx.sh", modelDir)
	}
	if need13B && !ltxMlx13BLooksPopulated(modelDir) {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx 13B weights missing under %s — run ./scripts/video/install_ltx_mlx.sh --13b-only", modelDir)
	}
	pythonBin := resolveLtxMlxPython(cfg, repoRoot)
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("ltx-mlx python missing at %s — run ./scripts/video/install_ltx_mlx.sh --venv-only", pythonBin)
	}
	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		if need13B {
			timeout = ltxMlx13BTimeoutSec
		} else {
			timeout = ltxMlxTimeoutSec
		}
	}
	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		if need13B {
			size = ltxMlx13BDefaultSize
		} else {
			size = ltxMlxDefaultSize
		}
	}
	frames := vcfg.Frames
	if frames <= 0 {
		if need13B {
			frames = ltxMlx13BDefaultFrames
		} else {
			frames = ltx16gDefaultFrames
		}
	}
	steps := vcfg.Steps
	if steps <= 0 {
		if need13B {
			steps = ltxMlx13BDefaultSteps
		} else {
			steps = ltxMlxDefaultSteps
		}
	}
	ditModel := "2b"
	if need13B {
		ditModel = "13b"
	}
	env := map[string]string{
		"LTX_PROFILE":            vcfg.Profile,
		"LTX_PROMPT":             prompt,
		"LTX_SIZE":               size,
		"LTX_FRAMES":             strconv.Itoa(frames),
		"LTX_STEPS":              strconv.Itoa(steps),
		"LTX_MODEL":              ditModel,
		"LTX_OUTPUT_PATH":        outputPath,
		"LTX_MLX_MODEL_DIR":      modelDir,
		"LTX_MLX_PYTHON":         pythonBin,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_DRY_RUN")); dry != "" {
		env["LTX_DRY_RUN"] = dry
	}
	if seed != nil {
		env["LTX_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	if keyframeDir != "" {
		env["VIDEO_KEYFRAME_DIR"] = keyframeDir
		env["VIDEO_CLEANUP_KEYFRAME_DIR"] = "1"
		if first := firstStillInDir(keyframeDir); first != "" {
			env["LTX_IMAGE"] = first
			env["VIDEO_IMAGE"] = first
		}
	}
	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func resolveLtxMlxPython(cfg model.ConfigV2, repoRoot string) string {
	if p := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MLX_PYTHON")); p != "" {
		return p
	}
	if p := expandUserPath(modality.PathFor(cfg, "ltx_mlx_venv")); p != "" {
		for _, name := range []string{"python3", "python"} {
			cand := filepath.Join(p, "bin", name)
			if st, err := os.Stat(cand); err == nil && !st.IsDir() {
				return cand
			}
		}
	}
	home := expandUserPath("~/.zerollama/third_party/ltx-mlx/venv/bin/python3")
	if st, err := os.Stat(home); err == nil && !st.IsDir() {
		return home
	}
	sibling := filepath.Join(filepath.Dir(repoRoot), "ltx-mlx", ".venv", "bin", "python3")
	if st, err := os.Stat(sibling); err == nil && !st.IsDir() {
		return sibling
	}
	if p, err := exec.LookPath("python3"); err == nil {
		return p
	}
	return "/usr/bin/python3"
}

func ltxMlxModelDirLooksPopulated(dir string) bool {
	if st, err := os.Stat(filepath.Join(dir, "tokenizer", "spiece.model")); err != nil || st.IsDir() {
		return false
	}
	if st, err := os.Stat(filepath.Join(dir, "text_encoder", "config.json")); err != nil || st.IsDir() {
		return false
	}
	matches, err := filepath.Glob(filepath.Join(dir, "*.safetensors"))
	if err != nil || len(matches) == 0 {
		matches, err = filepath.Glob(filepath.Join(dir, "ltxv-2b-0.9.8-distilled*.safetensors"))
	}
	return err == nil && len(matches) > 0
}

func ltxMlx13BLooksPopulated(dir string) bool {
	cands := []string{
		filepath.Join(dir, "LTX 13B", "ltxv-13b-0.9.8-distilled.safetensors"),
		filepath.Join(dir, "ltxv-13b-0.9.8-distilled.safetensors"),
	}
	for _, p := range cands {
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Size() > 0 {
			return true
		}
	}
	matches, err := filepath.Glob(filepath.Join(dir, "**", "ltxv-13b-0.9.8-distilled*.safetensors"))
	return err == nil && len(matches) > 0
}

func buildH3VideoPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "wan_c_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("video-c wrapper script not found at %s", scriptPath)
	}
	cli := strings.TrimSpace(envconfig.Var("ZEROLLAMA_VIDEO_CLI"))
	if cli == "" {
		cli = strings.TrimSpace(envconfig.Var("ZEROLLAMA_WAN_CLI"))
	}
	if cli == "" {
		cli = expandUserPath(modality.PathFor(cfg, "video_cli"))
	}
	if cli == "" {
		cli = expandUserPath(modality.PathFor(cfg, "wan_cli"))
	}
	cli = resolveRepoPath(repoRoot, cli)
	if cli == "" {
		return wanVideoJobPayload{}, errors.New("ZEROLLAMA_VIDEO_CLI / backend_paths.video_cli is required for h3")
	}
	if st, err := os.Stat(cli); err != nil || st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("video-cli not found: %s", cli)
	}
	ckpt := expandUserPath(modality.PathFor(cfg, "h3_ckpt_dir"))
	if ckpt == "" {
		ckpt = expandUserPath(modality.PathFor(cfg, "wan_ckpt_dir"))
	}
	if ckpt == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.h3_ckpt_dir is required")
	}
	if st, err := os.Stat(ckpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("H3 checkpoint dir missing at %s", ckpt)
	}
	if !h3CkptLooksPopulated(ckpt) {
		return wanVideoJobPayload{}, fmt.Errorf("H3 VAE missing under %s (need FL2VA/video_vae)", ckpt)
	}
	pythonBin := "/usr/bin/python3"
	if p, err := exec.LookPath("python3"); err == nil {
		pythonBin = p
	}
	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		if isH3Canvas768(vcfg.Profile) {
			timeout = h3768TimeoutSec
		} else {
			timeout = h3DefaultTimeoutSec
		}
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = h3TinyDefaultSteps
	}
	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		if isH3Canvas768(vcfg.Profile) {
			size = h3768Size
		} else {
			size = h3TinySize
		}
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = h3TinyFrames
	}
	layers := strings.TrimSpace(envconfig.Var("H3_DIT_LAYERS"))
	if layers == "" && vcfg.DitLayers > 0 {
		layers = strconv.Itoa(vcfg.DitLayers)
	}
	if layers == "" {
		layers = strconv.Itoa(h3DefaultDitLayers)
	}
	env := map[string]string{
		"VIDEO_FAMILY":           "h3",
		"VIDEO_CLI":              cli,
		"WAN_CLI":                cli,
		"WAN_CKPT_DIR":           ckpt,
		"WAN_PROMPT":             prompt,
		"WAN_SIZE":               size,
		"WAN_FRAMES":             strconv.Itoa(frames),
		"WAN_STEPS":              strconv.Itoa(steps),
		"WAN_OUTPUT_PATH":        outputPath,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
		"VIDEO_H3_LAYERS":        layers,
		"H3_DIT_LAYERS":          layers,
	}
	if steps >= h3768DefaultSteps {
		env["H3_SAMPLER"] = "res_multistep"
	}
	if seed != nil {
		env["WAN_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}
	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func h3CkptLooksPopulated(dir string) bool {
	candidates := []string{
		filepath.Join(dir, "FL2VA", "video_vae", "source"),
		filepath.Join(dir, "FL2VA", "video_vae"),
	}
	for _, p := range candidates {
		if st, err := os.Stat(p); err == nil && st.IsDir() {
			return true
		}
	}
	return false
}

// buildH3Wan2gpPayload queues MiniMax-H3 CUDA generate through Wan2GP (same control plane as LTX).
func buildH3Wan2gpPayload(cfg model.ConfigV2, vcfg model.VideoGenerationConfig, modelName, prompt string, seed *int64, submittedAt time.Time) (wanVideoJobPayload, error) {
	if strings.TrimSpace(prompt) == "" {
		return wanVideoJobPayload{}, errors.New("prompt is required")
	}
	repoRoot, err := trainingworker.RepoRoot()
	if err != nil || repoRoot == "" {
		return wanVideoJobPayload{}, errors.New("cannot locate repository root (set ZEROLLAMA_REPO or OLLAMA_TRAINING_PYTHONPATH)")
	}
	scriptPath := filepath.Join(repoRoot, "scripts", "video", "h3_video_generate.py")
	if _, err := os.Stat(scriptPath); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("h3 wan2gp wrapper script not found at %s", scriptPath)
	}

	wan2gpRepo := expandUserPath(modality.PathFor(cfg, "wan2gp_repo"))
	wan2gpCkpt := expandUserPath(modality.PathFor(cfg, "wan2gp_ckpt_dir"))
	if wan2gpRepo == "" {
		return wanVideoJobPayload{}, errors.New("backend_paths.wan2gp_repo is required for h3-wan2gp")
	}
	if wan2gpCkpt == "" {
		wan2gpCkpt = filepath.Join(wan2gpRepo, "ckpts")
	}
	if st, err := os.Stat(wan2gpRepo); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP repo missing at %s — clone sibling or run ./scripts/video/install_h3_wan2gp.sh", wan2gpRepo)
	}
	if st, err := os.Stat(wan2gpCkpt); err != nil || !st.IsDir() {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP checkpoint dir missing at %s — run ./scripts/video/install_h3_wan2gp.sh --weights-only", wan2gpCkpt)
	}
	if !h3Wan2gpCkptLooksPopulated(wan2gpCkpt, vcfg.Profile) {
		hint := "./scripts/video/install_h3_wan2gp.sh --weights-only"
		if isH3Wan2GPPrunedProfile(vcfg.Profile) {
			hint = "./scripts/video/install_h3_wan2gp.sh --pruned-only"
		}
		return wanVideoJobPayload{}, fmt.Errorf("MiniMax-H3 weights missing under %s — run %s", wan2gpCkpt, hint)
	}

	wan2gpVenv := expandUserPath(modality.PathFor(cfg, "wan2gp_venv"))
	if wan2gpVenv == "" {
		wan2gpVenv = filepath.Join(filepath.Dir(wan2gpCkpt), "venv")
		if filepath.Base(wan2gpCkpt) != "ckpts" {
			wan2gpVenv = filepath.Join(expandUserPath("~/.zerollama/third_party/wan2gp"), "venv")
		}
	}
	pythonBin := filepath.Join(wan2gpVenv, "bin", "python3")
	if _, err := os.Stat(pythonBin); err != nil {
		return wanVideoJobPayload{}, fmt.Errorf("Wan2GP venv python missing at %s — run ./scripts/video/install_h3_wan2gp.sh --venv-only", pythonBin)
	}

	outputPath := videoArtifactPath("{job_id}")
	timeout := vcfg.TimeoutSec
	if t := envconfig.WanVideoTimeoutSec(); t > 0 {
		timeout = t
	}
	if timeout <= 0 {
		timeout = h3Wan2GPTimeoutSec
	}

	size := strings.TrimSpace(vcfg.Size)
	if size == "" {
		size = h3Wan2GPDefaultSize
	}
	frames := vcfg.Frames
	if frames <= 0 {
		frames = h3Wan2GPDefaultFrames
	}
	steps := vcfg.Steps
	if steps <= 0 {
		steps = h3Wan2GPDefaultSteps
	}

	modelType := h3Wan2GPModelType(vcfg.Profile)
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MODEL_TYPE")); v != "" {
		modelType = v
	}

	env := map[string]string{
		"H3_PROFILE":             vcfg.Profile,
		"H3_MODEL_TYPE":          modelType,
		"H3_PROMPT":              prompt,
		"H3_SIZE":                size,
		"H3_FRAMES":              strconv.Itoa(frames),
		"H3_STEPS":               strconv.Itoa(steps),
		"H3_OUTPUT_PATH":         outputPath,
		"H3_MMGP_PROFILE":        h3MMGPProfile(vcfg),
		"H3_ATTENTION":           "sdpa",
		"WAN2GP_REPO":            wan2gpRepo,
		"WAN2GP_CKPT_DIR":        wan2gpCkpt,
		"WAN2GP_VENV":            wan2gpVenv,
		"WAN_SUBPROCESS_TIMEOUT": strconv.Itoa(timeout),
		"VIDEO_OUTPUT_PATH":      outputPath,
		"VIDEO_FRAMES":           strconv.Itoa(frames),
		"VIDEO_SIZE":             size,
	}
	if dry := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_DRY_RUN")); dry != "" {
		env["H3_DRY_RUN"] = dry
	}
	if seed != nil {
		env["H3_SEED"] = strconv.FormatInt(*seed, 10)
		env["VIDEO_SEED"] = strconv.FormatInt(*seed, 10)
	}

	return wanVideoJobPayload{
		ScriptPath:  scriptPath,
		PythonBin:   pythonBin,
		WorkingDir:  repoRoot,
		Env:         env,
		Timeout:     timeout,
		OutputPath:  outputPath,
		SubmittedAt: submittedAt.UTC().Format(time.RFC3339),
		VideoModel:  modelName,
		VideoSize:   size,
	}, nil
}

func isH3Wan2GPPrunedProfile(profile string) bool {
	p := strings.ToLower(strings.TrimSpace(profile))
	return p == h3ProfileFL2VAPruned || (strings.HasPrefix(p, "h3-fl2va") && strings.Contains(p, "pruned"))
}

func h3Wan2GPModelType(profile string) string {
	if isH3Wan2GPPrunedProfile(profile) {
		return "minimax_h3_fl2va_pruned"
	}
	return "minimax_h3_fl2va"
}

func h3MMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_H3_MMGP_PROFILE")); v != "" {
		return v
	}
	if cfg.VRAMTier == "16g" {
		return "5"
	}
	return "5"
}

func h3Wan2gpCkptLooksPopulated(dir, profile string) bool {
	dit := "MiniMax-H3-FL2VA_int8_convrot.safetensors"
	if isH3Wan2GPPrunedProfile(profile) {
		dit = "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
	}
	need := []string{
		dit,
		"minimax_h3_video_vae_fp8mix.safetensors",
		"MiniMax-H3-audio_vae_fp32.safetensors",
	}
	for _, n := range need {
		if st, err := os.Stat(filepath.Join(dir, n)); err != nil || st.IsDir() || st.Size() < 1024 {
			return false
		}
	}
	teDir := filepath.Join(dir, "Qwen3-VL-32B-Instruct")
	teCands := []string{
		filepath.Join(teDir, "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"),
		filepath.Join(teDir, "qwen3vl-32B-MiniMax-H3-Q2_K.gguf"),
		filepath.Join(teDir, "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
	}
	for _, p := range teCands {
		if st, err := os.Stat(p); err == nil && !st.IsDir() && st.Size() > 1024 {
			return true
		}
	}
	return false
}

func ltxWan2GPModelType(profile string) string {
	if isLtx25Profile(profile) {
		return "ltx2_25_22B_distilled"
	}
	if isLtx2BProfile(profile) {
		return "ltxv_2b_distilled"
	}
	return "ltxv_distilled"
}

func ltxMMGPProfile(cfg model.VideoGenerationConfig) string {
	if v := strings.TrimSpace(envconfig.Var("ZEROLLAMA_LTX_MMGP_PROFILE")); v != "" {
		return v
	}
	if isLtx25Profile(cfg.Profile) {
		// 22B + Gemma4: prefer heavier offload even on dual-GPU hosts.
		return "5"
	}
	if cfg.VRAMTier == "16g" {
		return "5"
	}
	if isLtx2BProfile(cfg.Profile) {
		return "4"
	}
	return "4"
}

func ltxCkptLooksPopulated(dir, profile string) bool {
	need := []string{
		"ltxv_0.9.8_13B_distilled_quanto_bf16_int8.safetensors",
		"ltxv_0.9.7_VAE.safetensors",
	}
	if isLtx25Profile(profile) {
		need = []string{
			"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
			"ltx-2.5-22b_video_vae_bf16.safetensors",
			"ltx-2.5-22b_audio_vae_bf16.safetensors",
			"gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
			"gemma4-12b-ltx-v1/tokenizer.json",
		}
		// Accept bf16 / nvfp4 DiT as alternate to int8.
		ditOK := false
		for _, n := range []string{
			"ltx-2.5-22b-distilled_diffusion_model_int8_convrot.safetensors",
			"ltx-2.5-22b-distilled_diffusion_model_bf16.safetensors",
			"ltx-2.5-22b-distilled_diffusion_model_nvfp4.safetensors",
		} {
			if st, err := os.Stat(filepath.Join(dir, n)); err == nil && !st.IsDir() && st.Size() >= 1024 {
				ditOK = true
				break
			}
		}
		if !ditOK {
			return false
		}
		need = []string{
			"ltx-2.5-22b_video_vae_bf16.safetensors",
			"ltx-2.5-22b_audio_vae_bf16.safetensors",
			"gemma4-12b-ltx-v1/gemma4-12b-ltx-v1_int8_convrot.safetensors",
			"gemma4-12b-ltx-v1/tokenizer.json",
		}
	} else if isLtx2BProfile(profile) {
		need = []string{
			"ltxv-2b-0.9.8-distilled-fp8.safetensors",
			"ltxv_0.9.7_VAE.safetensors",
		}
	}
	for _, n := range need {
		if st, err := os.Stat(filepath.Join(dir, n)); err != nil || st.IsDir() || st.Size() < 1024 {
			return false
		}
	}
	return true
}

func defaultWanTimeout(profile string) int {
	switch {
	case isWanA14BMLXProfile(profile):
		return wanA14BMLXTimeoutSec
	case isWanAnimate2MLXProfile(profile):
		return wanAnimate2MLXTimeoutSec
	case isWanA14BCudaProfile(profile):
		return wanA14BTimeoutSec
	case isWanDancerProfile(profile):
		return wanDancerTimeoutSec
	case isWanAnimate2Profile(profile):
		return wanAnimate2TimeoutSec
	case isWanAnimateProfile(profile):
		return wanAnimateTimeoutSec
	case profile == wanProfile22TI2V5B:
		return 3600
	case profile == wanProfile21T2V13B:
		return 2700
	default:
		return 2700
	}
}

// wanInstallProfile maps video_generation.profile to install_wan_video.sh --profile.
func wanInstallProfile(profile string) string {
	switch {
	case isWanA14BMLXProfile(profile):
		return "a14b-mlx"
	case isWanAnimate2MLXProfile(profile):
		return "animate2-mlx"
	case isWanA14BCudaProfile(profile):
		return "a14b"
	case isWanDancerProfile(profile):
		return "dancer"
	case isWanAnimate2Profile(profile):
		return "animate2"
	case isWanAnimateProfile(profile):
		return "animate"
	case profile == wanProfile22TI2V5B:
		return "2.2"
	case profile == wanProfile21T2V13B:
		return "1.3b"
	default:
		return "all"
	}
}

// wanCkptLooksPopulated is true when the checkpoint dir has at least one weight file.
// Walks nested dirs: Animate-2 HF snapshots keep weights under wan_animate_2/ and videomodel/,
// not the snapshot root (README + dirs only).
func wanCkptLooksPopulated(dir string) bool {
	found := false
	_ = filepath.WalkDir(dir, func(path string, d fs.DirEntry, err error) error {
		if err != nil || found {
			return err
		}
		if d.IsDir() {
			return nil
		}
		n := strings.ToLower(d.Name())
		if strings.HasSuffix(n, ".pth") || strings.HasSuffix(n, ".safetensors") || strings.HasSuffix(n, ".pt") {
			found = true
			return fs.SkipAll
		}
		return nil
	})
	return found
}

func videoArtifactRoot() string {
	return filepath.Join(envconfig.Models(), "generated")
}

// videoArtifactPath is under $OLLAMA_MODELS/generated so operators can prune one directory.
func videoArtifactPath(jobID string) string {
	return filepath.Join(videoArtifactRoot(), jobID+".mp4")
}

func expandUserPath(p string) string {
	p = strings.TrimSpace(p)
	if p == "" {
		return ""
	}
	if strings.HasPrefix(p, "~/") {
		home, err := os.UserHomeDir()
		if err != nil {
			return p
		}
		return filepath.Join(home, p[2:])
	}
	return p
}

// resolveRepoPath expands ~ and joins repo-relative paths (e.g. x/video-c/video-cli).
func resolveRepoPath(repoRoot, p string) string {
	p = expandUserPath(p)
	if p == "" || filepath.IsAbs(p) {
		return p
	}
	if repoRoot == "" {
		return p
	}
	return filepath.Join(repoRoot, p)
}

// safeVideoArtifactPath rejects paths outside generated/ so a malicious resultJson cannot
// serve arbitrary files via GET /v1/videos/:id/content.
func safeVideoArtifactPath(path string) (string, error) {
	root := videoArtifactRoot()
	absRoot, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	if err := os.MkdirAll(absRoot, 0o755); err != nil {
		return "", err
	}
	absPath, err := filepath.Abs(path)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(absRoot, absPath)
	if err != nil || strings.HasPrefix(rel, "..") {
		return "", errors.New("output path outside generated video directory")
	}
	if _, err := os.Stat(absPath); err != nil {
		return "", err
	}
	return absPath, nil
}

type trainingJobWire struct {
	Status     string `json:"status"`
	ResultJSON string `json:"resultJson"`
	Error      string `json:"error"`
}

// completedVideoOutputFromJob inspects a training job object and returns the output
// file path when the job has completed successfully. It also returns an HTTP status
// code for error responses:
//   - 202 when the job is still queued or running
//   - 410 when cancelled
//   - 502 when the result is malformed
//   - 500 when the job failed
func completedVideoOutputFromJob(jobJSON json.RawMessage) (path string, httpStatus int, err error) {
	var job trainingJobWire
	if err := json.Unmarshal(jobJSON, &job); err != nil {
		return "", http.StatusBadGateway, err
	}
	switch job.Status {
	case "completed":
		if job.ResultJSON != "" {
			var result map[string]any
			if err := json.Unmarshal([]byte(job.ResultJSON), &result); err == nil {
				if p, ok := result["output_path"].(string); ok && p != "" {
					return p, 0, nil
				}
			}
		}
		return "", http.StatusBadGateway, errors.New("job completed but no output_path in result")
	case "failed":
		msg := job.Error
		if msg == "" {
			msg = "video generation failed"
		}
		return "", http.StatusInternalServerError, errors.New(msg)
	case "pending", "running", "queued", "promoted":
		return "", http.StatusAccepted, errors.New("video is not ready yet; poll GET /v1/videos/:id until status is completed")
	case "cancelled":
		return "", http.StatusGone, errors.New("video job was cancelled")
	default:
		return "", http.StatusBadRequest, fmt.Errorf("video job status %q", job.Status)
	}
}
