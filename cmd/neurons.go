package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/server"
	"github.com/ollama/ollama/server/neuronatlas"
	"github.com/ollama/ollama/server/neuroncatalog"
	"github.com/ollama/ollama/server/neuronmap"
	"github.com/ollama/ollama/server/neuronresidual"
)

// NewNeuronsCommand groups neuron catalog helpers (index / map).
func NewNeuronsCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "neurons",
		Short: "Neuron catalog helpers (index / map / calibrate MLP channels)",
	}
	cmd.AddCommand(newNeuronsIndexCommand())
	cmd.AddCommand(newNeuronsMapCommand())
	cmd.AddCommand(newNeuronsCalibrateResidualCommand())
	return cmd
}

func newNeuronsCalibrateResidualCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "calibrate-residual MODEL",
		Short: "Measure per-layer leaving-residual L2 medians for dose_unit residual",
		Long: `Run one generate on a running serve and store median leaving-residual
L2 norms under $OLLAMA_MODELS/neuron-residuals/<digest>.json.

Requires a Go-engine model (qwen3 / gemma3 / gemma3n / gemma4 / gptoss / …).
Does not start serve. Lab ports only from agents.
`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return runNeuronsCalibrateResidual(cmd, args[0])
		},
	}
	return cmd
}

func runNeuronsCalibrateResidual(cmd *cobra.Command, modelName string) error {
	client, err := api.ClientFromEnvironment()
	if err != nil {
		return err
	}
	m, err := server.GetModel(modelName)
	if err != nil {
		return err
	}
	digest := strings.TrimSpace(m.WeightBlobDigest)
	if digest == "" {
		return fmt.Errorf("model %s has no weight blob digest", modelName)
	}
	path := neuronresidual.PathForDigest(envconfig.Models(), digest)
	if path == "" {
		return fmt.Errorf("could not resolve median path")
	}

	var medians map[int]float32
	err = client.Generate(cmd.Context(), &api.GenerateRequest{
		Model:  modelName,
		Prompt: neuronresidual.DefaultCalibratePrompt,
		Options: map[string]any{
			"num_predict":        1,
			"temperature":        0,
			"calibrate_residual": true,
		},
	}, func(res api.GenerateResponse) error {
		if res.Done && len(res.ResidualMedians) > 0 {
			medians = res.ResidualMedians
		}
		return nil
	})
	if err != nil {
		return err
	}
	if len(medians) == 0 {
		return fmt.Errorf("no residual medians returned; ensure the model runs on the Go engine and the prompt tokenizes to ≥2 tokens")
	}
	if err := neuronresidual.Write(path, digest, neuronresidual.DefaultCalibratePrompt, medians); err != nil {
		return err
	}
	summary := map[string]any{
		"model":   modelName,
		"digest":  digest,
		"path":    path,
		"layers":  len(medians),
		"prompt":  neuronresidual.DefaultCalibratePrompt,
		"medians": medians,
	}
	enc := json.NewEncoder(cmd.OutOrStdout())
	enc.SetIndent("", "  ")
	return enc.Encode(summary)
}

func newNeuronsIndexCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "index MODEL",
		Short: "Write a static weight atlas snapshot for a pulled GGUF",
		Long: `Index any local GGUF into $OLLAMA_MODELS/atlases/<digest>.json.

Runs in this process against the models directory. Does not start serve and
does not call a running server. MLX safetensors and models without a local
GGUF path are refused. Dense ffn_down column norms and tokenizer vocab are
stored when present. Causal steer still requires neurons map on a supported runner.

See docs/design/surfaces/living-atlas.md.
`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			return runNeuronsIndex(cmd, args[0])
		},
	}
	return cmd
}

func runNeuronsIndex(cmd *cobra.Command, modelName string) error {
	m, err := server.GetModel(modelName)
	if err != nil {
		return err
	}
	digest := strings.TrimSpace(m.WeightBlobDigest)
	if err := neuronatlas.RefuseIndex(m.IsMLX(), m.ModelPath, digest); err != nil {
		return err
	}
	snap, err := neuronatlas.IndexGGUF(neuronatlas.IndexOpts{
		Model:    modelName,
		Digest:   digest,
		GGUFPath: m.ModelPath,
	})
	if err != nil {
		return err
	}
	path, err := neuronatlas.WriteFile(snap)
	if err != nil {
		return err
	}
	summary := map[string]any{
		"model":       modelName,
		"digest":      digest,
		"path":        path,
		"fingerprint": snap.Fingerprint,
		"coverage":    snap.Coverage,
		"layers":      len(snap.Layers),
		"tensors":     len(snap.Tensors),
		"vocab":       len(snap.Vocab),
	}
	enc := json.NewEncoder(cmd.OutOrStdout())
	enc.SetIndent("", "  ")
	return enc.Encode(summary)
}

func newNeuronsMapCommand() *cobra.Command {
	var (
		promptsPath string
		neurons     string
		layer       int
		sample      int
		all         bool
		yes         bool
		controls    int
		heldOut     int
		seed        int64
		numPredict  int
		checkpoint  string
		outPath     string
		attach      bool
		modelsFlag  string
		expertFlag  int
		expertSet   bool
	)
	cmd := &cobra.Command{
		Use:   "map [MODEL]",
		Short: "Calibrate MLP neuron switches on a loaded Qwen GGUF (dense or MoE)",
		Long: `Measure fluent peaks for MLP channels on the GGUF that serve has pulled.

Mapping is off until the server has ZEROLLAMA_NEURON_MAP set: 1 for any named
model, or a comma-separated allowlist (qwen3:8b,qwen3.5:4b). With an allowlist
and no model argument, every listed model is mapped. --models narrows that set
and cannot add a model the server has not allowed.

ZEROLLAMA_NEURON_MAP_NEURONS is the other end: L9.N7601,L10.N4140 or @file.
When it is set, the map calibrates those channels (optionally narrowed with
--neurons or --layer) and will not run --sample/--all. When it is empty,
--neurons or the seed addresses are used, or a layer sweep.

Uses written residual length (not a fixed raw),
same-layer random controls, and held-out prompts. A row becomes status
"switch" only when the span gate passes; otherwise "moves" or "breaks".

Requires a running zerollama serve (OLLAMA_HOST). Lab ports only from agents.
Does not train weights or a decisions head.
`,
		Args: cobra.MaximumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			policy := neuronmap.ParsePolicy(envconfig.NeuronMap())
			var modelArgs []string
			if len(args) == 1 {
				modelArgs = append(modelArgs, args[0])
			}
			if modelsFlag != "" {
				modelArgs = append(modelArgs, modelsFlag)
			}
			models, err := neuronmap.SelectModels(policy, modelArgs)
			if err != nil {
				return err
			}
			prompts, err := loadPrompts(promptsPath)
			if err != nil {
				return err
			}
			neuronArgs, err := neuronmap.ParseNeuronList(neurons)
			if err != nil {
				return err
			}
			interest, err := neuronmap.LoadInterest(envconfig.NeuronMapNeurons())
			if err != nil {
				return err
			}
			cands, err := neuronmap.SelectNeurons(interest, neuronArgs, layer, sample > 0 || all)
			if err != nil {
				return err
			}
			if all && !yes {
				return fmt.Errorf("--all requires --yes")
			}
			if (sample > 0 || all) && layer < 0 {
				return fmt.Errorf("--sample/--all require --layer")
			}
			expertSet = cmd.Flags().Changed("expert")
			var expertPtr *int
			if expertSet {
				e := expertFlag
				expertPtr = &e
			}

			ctx, cancel := context.WithTimeout(cmd.Context(), 12*time.Hour)
			defer cancel()

			client, err := api.ClientFromEnvironment()
			if err != nil {
				return err
			}

			for _, model := range models {
				oneOut := outPath
				if len(models) > 1 && outPath != "" {
					oneOut = filepath.Join(outPath, sanitizeModelFile(model)+".json")
				}
				ckpt := checkpoint
				if len(models) > 1 && checkpoint != "" {
					ckpt = checkpoint + "." + sanitizeModelFile(model)
				}
				if err := mapOneNeuronModel(ctx, cmd, client, mapNeuronJob{
					model: model, prompts: prompts, cands: cands, layer: layer, expert: expertPtr, sample: sample,
					all: all, yes: yes, controls: controls, heldOut: heldOut, seed: seed,
					numPredict: numPredict, checkpoint: ckpt, outPath: oneOut, attach: attach,
				}); err != nil {
					return fmt.Errorf("%s: %w", model, err)
				}
			}
			return nil
		},
	}
	cmd.Flags().StringVar(&promptsPath, "prompts", "", "prompt file (one per line); default built-in English set")
	cmd.Flags().StringVar(&neurons, "neurons", "", "comma-separated L9.N7601 / L9.E3.N1 list (default: ZEROLLAMA_NEURON_MAP_NEURONS, else seed addresses)")
	cmd.Flags().StringVar(&modelsFlag, "models", "", "comma-separated models to map (must be allowed by ZEROLLAMA_NEURON_MAP)")
	cmd.Flags().IntVar(&layer, "layer", -1, "layer for --sample / --all")
	cmd.Flags().IntVar(&expertFlag, "expert", 0, "MoE expert id for --sample/--all (-1 = shared); required on MoE files")
	cmd.Flags().IntVar(&sample, "sample", 0, "random channels in --layer")
	cmd.Flags().BoolVar(&all, "all", false, "every channel in --layer (requires --yes)")
	cmd.Flags().BoolVar(&yes, "yes", false, "confirm expensive --all")
	cmd.Flags().IntVar(&controls, "controls", neuronmap.DefaultControls, "same-layer random controls")
	cmd.Flags().IntVar(&heldOut, "held-out", neuronmap.DefaultHeldOut, "trailing prompts reserved for confirm")
	cmd.Flags().Int64Var(&seed, "seed", 42, "RNG seed")
	cmd.Flags().IntVar(&numPredict, "num-predict", neuronmap.DefaultNumPredict, "max new tokens per rollout")
	cmd.Flags().StringVar(&checkpoint, "checkpoint", "", "JSONL resume path")
	cmd.Flags().StringVar(&outPath, "out", "", "catalog JSON output path (directory when mapping more than one model)")
	cmd.Flags().BoolVar(&attach, "attach", false, "write backend_paths.neuron_catalog on the model")
	return cmd
}

type mapNeuronJob struct {
	model      string
	prompts    []string
	cands      []neuronmap.Candidate
	layer      int
	expert     *int
	sample     int
	all        bool
	yes        bool
	controls   int
	heldOut    int
	seed       int64
	numPredict int
	checkpoint string
	outPath    string
	attach     bool
}

func mapOneNeuronModel(ctx context.Context, cmd *cobra.Command, client *api.Client, job mapNeuronJob) error {
	model := job.model
	prompts := job.prompts
	cands := append([]neuronmap.Candidate(nil), job.cands...)
	layer, sample, all, yes := job.layer, job.sample, job.all, job.yes
	controls, heldOut, seed := job.controls, job.heldOut, job.seed
	numPredict, checkpoint, outPath, attach := job.numPredict, job.checkpoint, job.outPath, job.attach
	expert := job.expert

	// blobDigest comes from the serve that measured the GGUF (column-norms),
	// not from a local GetModel — CLI and host may not share the same blobs.
	blobDigest := ""

	// Discover (layer, expert) pairs we need norms for.
	type normNeed struct {
		layer  int
		expert *int
	}
	needs := map[string]normNeed{}
	needKey := func(l int, e *int) string {
		if e == nil {
			return fmt.Sprintf("%d:", l)
		}
		return fmt.Sprintf("%d:%d", l, *e)
	}
	addNeed := func(l int, e *int) {
		needs[needKey(l, e)] = normNeed{layer: l, expert: e}
	}
	for _, c := range cands {
		e := c.Expert
		if e == nil {
			e = expert
		}
		addNeed(c.Layer, e)
	}
	if sample > 0 || all {
		addNeed(layer, expert)
	}
	if len(needs) == 0 {
		addNeed(0, expert) // probe for seed resolve
	}

	var fp neuroncatalog.Fingerprint
	norms := map[int][]float32{}
	expertNorms := map[int]map[int][]float32{}
	hasMTP := false

	fetchNorms := func(l int, e *int) error {
		if e == nil {
			if _, ok := norms[l]; ok {
				return nil
			}
		} else if expertNorms[l] != nil {
			if _, ok := expertNorms[l][*e]; ok {
				return nil
			}
		}
		bodyMap := map[string]any{"model": model, "layer": l}
		if e != nil {
			bodyMap["expert"] = *e
		}
		body, err := json.Marshal(bodyMap)
		if err != nil {
			return err
		}
		u := envconfig.ConnectableHost().JoinPath("/api/neurons/column-norms")
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, u.String(), bytes.NewReader(body))
		if err != nil {
			return err
		}
		req.Header.Set("Content-Type", "application/json")
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			return fmt.Errorf("column-norms: is zerollama serve running? %w", err)
		}
		defer resp.Body.Close()
		raw, err := io.ReadAll(resp.Body)
		if err != nil {
			return err
		}
		if resp.StatusCode >= 400 {
			return fmt.Errorf("column-norms: %s", extractAPIError(raw, resp.Status))
		}
		var out struct {
			Architecture      string    `json:"architecture"`
			BlockCount        int       `json:"block_count"`
			EmbeddingLength   int       `json:"embedding_length"`
			FeedForwardLength int       `json:"feed_forward_length"`
			BlobDigest        string    `json:"blob_digest"`
			Norms             []float32 `json:"norms"`
			HasMTP            bool      `json:"has_mtp"`
		}
		if err := json.Unmarshal(raw, &out); err != nil {
			return err
		}
		fp = neuroncatalog.Fingerprint{
			Architecture: out.Architecture,
			BlockCount:   out.BlockCount,
			EmbeddingLen: out.EmbeddingLength,
			FeedForward:  out.FeedForwardLength,
		}
		if d := strings.TrimSpace(out.BlobDigest); d != "" {
			blobDigest = d
		}
		if e != nil {
			if expertNorms[l] == nil {
				expertNorms[l] = map[int][]float32{}
			}
			expertNorms[l][*e] = out.Norms
		} else {
			norms[l] = out.Norms
		}
		hasMTP = out.HasMTP
		return nil
	}

	// If defaulting to seed, need fingerprint first — probe layer 0.
	if len(cands) == 0 && sample == 0 && !all {
		if err := fetchNorms(0, expert); err != nil {
			return err
		}
		seeds, err := neuroncatalog.MatchingSeedAddresses(fp)
		if err != nil {
			return err
		}
		for _, s := range seeds {
			cands = append(cands, neuronmap.Candidate{Layer: s.Layer, Expert: s.Expert, N: s.N, Label: s.Label})
			addNeed(s.Layer, s.Expert)
		}
		delete(needs, needKey(0, expert))
		for _, s := range seeds {
			addNeed(s.Layer, s.Expert)
		}
	}

	for _, need := range needs {
		if need.layer < 0 {
			continue
		}
		if err := fetchNorms(need.layer, need.expert); err != nil {
			return err
		}
	}
	if strings.TrimSpace(blobDigest) == "" {
		return fmt.Errorf("column-norms response missing blob_digest; rebuild/restart serve so measured rows stamp the server weight digest")
	}

	ckptPath := checkpoint
	if ckptPath == "" {
		ckptPath = filepath.Join(os.TempDir(), "zerollama-neuron-map-"+sanitizeModelFile(model)+".jsonl")
	}
	ckpt, err := neuronmap.OpenCheckpoint(ckptPath)
	if err != nil {
		return err
	}

	gen := &chatGenerater{
		client:     client,
		model:      model,
		numPredict: numPredict,
	}

	fileDense, fileRouted := neuronmap.MapFileGates(fp.Architecture, len(norms), len(expertNorms))
	res, err := neuronmap.RunMap(ctx, gen, neuronmap.MapOpts{
		Model:       model,
		Fingerprint: fp,
		BlobDigest:  blobDigest,
		Norms:       norms,
		ExpertNorms: expertNorms,
		FileDense:   fileDense,
		FileRouted:  fileRouted,
		Prompts:     prompts,
		HeldOut:     heldOut,
		Controls:    controls,
		Candidates:  cands,
		Layer:       layer,
		Expert:      expert,
		Sample:      sample,
		All:         all,
		Yes:         yes,
		NumPredict:  numPredict,
		Seed:        seed,
		Checkpoint:  ckpt,
	})
	if err != nil {
		return err
	}

	if outPath == "" {
		outPath = filepath.Join(envconfig.Models(), "neuron-catalogs", sanitizeModelFile(model)+".json")
	}
	if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return err
	}
	if err := neuroncatalog.WriteFile(outPath, model, fp, res.Rows); err != nil {
		return err
	}

	summary := map[string]any{
		"model":             model,
		"path":              outPath,
		"checkpoint":        ckptPath,
		"prompt_hash":       res.PromptHash,
		"collapse_by_layer": res.CollapseByLayer,
		"rows":              len(res.Rows),
		"has_mtp":           hasMTP,
		"think":             false,
		"temperature":       0,
		"seed":              seed,
		"num_predict":       numPredict,
	}
	enc := json.NewEncoder(cmd.OutOrStdout())
	enc.SetIndent("", "  ")
	if err := enc.Encode(summary); err != nil {
		return err
	}

	if attach {
		body, err := os.ReadFile(outPath)
		if err != nil {
			return err
		}
		return postNeuronAttach(ctx, model, body, cmd.OutOrStdout())
	}
	fmt.Fprintf(cmd.ErrOrStderr(), "wrote %s; pass --attach to set backend_paths.neuron_catalog\n", outPath)
	return nil
}

func loadPrompts(path string) ([]string, error) {
	if strings.TrimSpace(path) == "" {
		return append([]string(nil), neuronmap.DefaultPrompts...), nil
	}
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var out []string
	for _, line := range strings.Split(string(b), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		out = append(out, line)
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no prompts in %s", path)
	}
	return out, nil
}

func sanitizeModelFile(modelName string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			return r
		case r == '/' || r == ':':
			return '-'
		default:
			return '_'
		}
	}, modelName)
}

type chatGenerater struct {
	client     *api.Client
	model      string
	numPredict int
}

func (g *chatGenerater) Generate(ctx context.Context, prompt string, layer int, expert *int, n int, raw float32) (string, int, error) {
	think := &api.ThinkValue{Value: false}
	req := &api.ChatRequest{
		Model: g.model,
		Messages: []api.Message{
			{Role: "user", Content: prompt},
		},
		Stream: new(bool), // non-stream
		Think:  think,
		Options: map[string]any{
			"temperature": float32(0),
			"num_predict": g.numPredict,
			"seed":        0,
		},
	}
	*req.Stream = false
	if layer >= 0 && n >= 0 && raw != 0 {
		push := map[string]any{"layer": layer, "n": n, "raw": raw}
		if expert != nil {
			push["expert"] = *expert
		}
		req.Options["neurons"] = []map[string]any{push}
	}
	var reply strings.Builder
	hits := -1 // unknown until the done chunk reports NeuronExpertHits
	err := g.client.Chat(ctx, req, func(cr api.ChatResponse) error {
		if cr.Message.Content != "" {
			reply.WriteString(cr.Message.Content)
		}
		if cr.Done && expert != nil && cr.NeuronExpertHits != nil {
			if h, ok := cr.NeuronExpertHits[layer]; ok {
				hits = h
			} else {
				hits = 0
			}
		}
		return nil
	})
	if err != nil {
		return "", 0, err
	}
	return reply.String(), hits, nil
}

func postNeuronAttach(ctx context.Context, model string, catalog []byte, out io.Writer) error {
	body, err := json.Marshal(map[string]any{
		"model":   model,
		"catalog": json.RawMessage(catalog),
	})
	if err != nil {
		return err
	}
	u := envconfig.ConnectableHost().JoinPath("/api/neurons/attach")
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u.String(), bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("neurons attach: %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 400 {
		return fmt.Errorf("attach: %s", extractAPIError(raw, resp.Status))
	}
	_, err = out.Write(raw)
	return err
}

func extractAPIError(raw []byte, status string) string {
	var errBody struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(raw, &errBody) == nil && errBody.Error != "" {
		return errBody.Error
	}
	return status + ": " + string(raw)
}
