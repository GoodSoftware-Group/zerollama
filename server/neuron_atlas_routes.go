package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/server/neuronatlas"
	"github.com/ollama/ollama/server/neuroncatalog"
)

// AtlasModelHandler serves GET /api/atlas/:model
func (s *Server) AtlasModelHandler(c *gin.Context) {
	snap, m, err := loadAtlasSnapshot(c.Param("model"))
	if err != nil {
		writeAtlasErr(c, err)
		return
	}
	recs, err := neuroncatalog.LoadWithModelCatalog(neuronCatalogPath(m))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	causal, related := neuronatlas.LinkCatalog(snap, recs)
	counts := neuronatlas.CountLinks(causal, related)
	c.JSON(http.StatusOK, gin.H{
		"model":       snap.Model,
		"digest":      snap.Digest,
		"fingerprint": snap.Fingerprint,
		"coverage":    snap.Coverage,
		"tensors":     len(snap.Tensors),
		"layers":      len(snap.Layers),
		"vocab":       len(snap.Vocab),
		"catalog":     counts,
		"causal":      causal,
		"related":     related,
		"steer":       neuronatlas.SteerForSnapshot(snap),
		"attn_proj":   neuronatlas.AttnProj(snap),
		"status":      "unexplored",
		"provenance":  "weight",
	})
}

// AtlasLayerHandler serves GET /api/atlas/:model/layers/:layer
func (s *Server) AtlasLayerHandler(c *gin.Context) {
	snap, m, err := loadAtlasSnapshot(c.Param("model"))
	if err != nil {
		writeAtlasErr(c, err)
		return
	}
	layerTok := strings.TrimSpace(c.Param("layer"))
	layerTok = strings.TrimPrefix(strings.ToLower(layerTok), "l")
	layer, err := strconv.Atoi(layerTok)
	if err != nil || layer < 0 {
		c.JSON(http.StatusBadRequest, gin.H{"error": "layer must be a non-negative integer"})
		return
	}
	ls, ok := snap.Layers[strconv.Itoa(layer)]
	if !ok {
		c.JSON(http.StatusNotFound, gin.H{"error": fmt.Sprintf("layer %d not in snapshot", layer)})
		return
	}
	recs, err := neuroncatalog.LoadWithModelCatalog(neuronCatalogPath(m))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	causal, related := neuronatlas.LinkCatalog(snap, recs)
	layerCausal, layerRelated := filterLayerLinks(causal, layer), filterLayerLinks(related, layer)
	c.JSON(http.StatusOK, gin.H{
		"model":            snap.Model,
		"digest":           snap.Digest,
		"layer":            layer,
		"tensors":          ls.Tensors,
		"ffn_down_norms":   ls.FFNDownNorms,
		"ffn_down_shape":   ls.FFNDownShape,
		"ffn_down_skipped": ls.FFNDownSkipped,
		"expert_tensors":   ls.ExpertTensors,
		"causal":           layerCausal,
		"related":          layerRelated,
		"steer":            neuronatlas.SteerForLayerSnapshot(snap, ls),
		"status":           layerStatus(layerCausal, layerRelated, ls),
		"provenance":       "weight",
	})
}

func filterLayerLinks(rows []neuronatlas.LinkedRecord, layer int) []neuronatlas.LinkedRecord {
	out := make([]neuronatlas.LinkedRecord, 0)
	for _, r := range rows {
		if r.Layer == layer {
			out = append(out, r)
		}
	}
	return out
}

func layerStatus(causal, related []neuronatlas.LinkedRecord, ls neuronatlas.LayerSnapshot) string {
	for _, r := range causal {
		if strings.EqualFold(r.Status, neuroncatalog.StatusSwitch) {
			return neuroncatalog.StatusSwitch
		}
	}
	for _, r := range append(causal, related...) {
		if s := strings.ToLower(strings.TrimSpace(r.Status)); s != "" && s != neuroncatalog.StatusPublished {
			return s
		}
	}
	if len(ls.FFNDownNorms) > 0 || ls.FFNDownSkipped != "" || len(ls.ExpertTensors) > 0 {
		return "unexplored"
	}
	return "unexplored"
}

// AtlasTokensHandler serves GET /api/atlas/:model/tokens?q=&k=&scan=
func (s *Server) AtlasTokensHandler(c *gin.Context) {
	snap, m, err := loadAtlasSnapshot(c.Param("model"))
	if err != nil {
		writeAtlasErr(c, err)
		return
	}
	q := c.Query("q")
	k := 20
	if raw := strings.TrimSpace(c.Query("k")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 {
			c.JSON(http.StatusBadRequest, gin.H{"error": "k must be a positive integer"})
			return
		}
		k = n
	}
	if k > neuronatlas.MaxTokenK {
		k = neuronatlas.MaxTokenK
	}
	forceScan := c.Query("scan") == "1" || strings.EqualFold(c.Query("scan"), "true")
	ggufPath := ""
	if m != nil {
		ggufPath = m.ModelPath
	}
	res, err := neuronatlas.SearchTokens(snap, ggufPath, q, k, forceScan)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	lexical := make([]gin.H, 0, len(res.Lexical))
	for _, h := range res.Lexical {
		lexical = append(lexical, gin.H{
			"id":         h.ID,
			"token":      h.Token,
			"rank":       h.Rank,
			"provenance": "lexical",
		})
	}
	cosine := make([]gin.H, 0, len(res.Cosine))
	for _, h := range res.Cosine {
		cosine = append(cosine, gin.H{
			"id":         h.ID,
			"token":      h.Token,
			"score":      h.Score,
			"provenance": h.Provenance,
		})
	}
	body := gin.H{
		"model":   snap.Model,
		"digest":  snap.Digest,
		"query":   res.Query,
		"lexical": lexical,
		"cosine":  cosine,
	}
	if res.QueryToken != nil {
		body["query_token"] = gin.H{
			"id":    res.QueryToken.ID,
			"token": res.QueryToken.Token,
			"rank":  res.QueryToken.Rank,
		}
	}
	if res.CosineNote != "" {
		body["cosine_note"] = res.CosineNote
	}
	c.JSON(http.StatusOK, body)
}

type atlasMissingError struct {
	model  string
	digest string
}

func (e atlasMissingError) Error() string {
	if e.digest == "" {
		return fmt.Sprintf("atlas snapshot missing for %s; run: zerollama neurons index %s", e.model, e.model)
	}
	return fmt.Sprintf("atlas snapshot missing for %s (digest %s); run: zerollama neurons index %s", e.model, e.digest, e.model)
}

func loadAtlasSnapshot(modelName string) (*neuronatlas.Snapshot, *Model, error) {
	modelName = strings.TrimSpace(modelName)
	if modelName == "" {
		return nil, nil, fmt.Errorf("model is required")
	}
	m, err := GetModel(modelName)
	if err != nil {
		return nil, nil, err
	}
	if m.IsMLX() {
		return nil, m, fmt.Errorf("atlas refuses safetensors/MLX models until a reader exists")
	}
	digest := strings.TrimSpace(m.WeightBlobDigest)
	if digest == "" {
		return nil, m, fmt.Errorf("model %s has no weight blob digest", modelName)
	}
	path := neuronatlas.PathForDigest(digest)
	snap, err := neuronatlas.ReadFile(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return nil, m, atlasMissingError{model: modelName, digest: digest}
		}
		return nil, m, err
	}
	return snap, m, nil
}

// AtlasObserveHandler serves GET /api/atlas/:model/observe by proxying the
// loaded runner's GET /observe. It does not call GetRunner.
func (s *Server) AtlasObserveHandler(c *gin.Context) {
	s.proxyAtlasRunner(c, "/observe", map[string]string{
		"channels": c.Query("channels"),
		"layer":    c.Query("layer"),
	}, "neuron observe is off or unavailable on the loaded runner", "invalid observe payload")
}

// AtlasDiscoverHandler serves GET /api/atlas/:model/discover by proxying the
// loaded runner's GET /discover. It does not call GetRunner.
func (s *Server) AtlasDiscoverHandler(c *gin.Context) {
	s.proxyAtlasRunner(c, "/discover", map[string]string{
		"layer": c.Query("layer"),
	}, "neuron observe is off or unavailable on the loaded runner", "invalid discover payload")
}

func (s *Server) proxyAtlasRunner(c *gin.Context, path string, query map[string]string, notFoundMsg, badJSONMsg string) {
	modelName := strings.TrimSpace(c.Param("model"))
	if modelName == "" {
		c.JSON(http.StatusBadRequest, gin.H{"error": "model is required"})
		return
	}
	m, err := GetModel(modelName)
	if err != nil {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}
	if m.IsMLX() {
		c.JSON(http.StatusBadRequest, gin.H{"error": "neuron observe requires a GGUF Go-engine model"})
		return
	}
	port := 0
	if s.sched != nil {
		port = s.sched.LoadedRunnerPort(m)
	}
	if port <= 0 {
		c.JSON(http.StatusNotFound, gin.H{"error": "model is not loaded in the Go engine"})
		return
	}
	q := url.Values{}
	for k, v := range query {
		if v != "" {
			q.Set(k, v)
		}
	}
	qs := ""
	if enc := q.Encode(); enc != "" {
		qs = "?" + enc
	}
	req, err := http.NewRequestWithContext(c.Request.Context(), http.MethodGet, fmt.Sprintf("http://127.0.0.1:%d%s%s", port, path, qs), nil)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": err.Error()})
		return
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": err.Error()})
		return
	}
	if resp.StatusCode == http.StatusNotFound {
		c.JSON(http.StatusNotFound, gin.H{"error": notFoundMsg})
		return
	}
	if resp.StatusCode >= 400 {
		c.JSON(resp.StatusCode, gin.H{"error": string(body)})
		return
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil {
		c.JSON(http.StatusBadGateway, gin.H{"error": badJSONMsg})
		return
	}
	payload["model"] = modelName
	payload["digest"] = strings.TrimSpace(m.WeightBlobDigest)
	c.JSON(http.StatusOK, payload)
}

func writeAtlasErr(c *gin.Context, err error) {
	var missing atlasMissingError
	if errors.As(err, &missing) {
		c.JSON(http.StatusNotFound, gin.H{"error": err.Error()})
		return
	}
	msg := err.Error()
	if errors.Is(err, os.ErrNotExist) || strings.Contains(msg, "not found") {
		c.JSON(http.StatusNotFound, gin.H{"error": msg})
		return
	}
	if strings.Contains(msg, "refuses") || strings.Contains(msg, "required") {
		c.JSON(http.StatusBadRequest, gin.H{"error": msg})
		return
	}
	c.JSON(http.StatusBadRequest, gin.H{"error": msg})
}
