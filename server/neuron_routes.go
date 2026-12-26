package server

import (
	"fmt"
	"net/http"
	"strconv"
	"strings"

	"github.com/gin-gonic/gin"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

// NeuronsModelsHandler lists catalog model names.
func (s *Server) NeuronsModelsHandler(c *gin.Context) {
	path := catalogPathForName(c.Query("model"))
	models, err := neuroncatalog.ModelsWithModelCatalog(path)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	c.JSON(http.StatusOK, gin.H{"models": models})
}

// NeuronSearchHandler serves GET /api/neurons/:model/search?q=...
func (s *Server) NeuronSearchHandler(c *gin.Context) {
	model := c.Param("model")
	q := c.Query("q")
	hits, err := neuroncatalog.SearchWithModelCatalog(model, q, catalogPathForName(model))
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": err.Error()})
		return
	}
	out := make([]gin.H, 0, len(hits))
	for _, r := range hits {
		out = append(out, gin.H{
			"model":    r.Model,
			"id":       r.ID(),
			"layer":    r.Layer,
			"n":        r.N,
			"sign":     r.Sign,
			"label":    r.Label,
			"peak_raw": r.PeakRaw,
			"status":   r.Status,
		})
	}
	c.JSON(http.StatusOK, gin.H{"model": model, "q": strings.TrimSpace(q), "neurons": out})
}

// NeuronLookupHandler serves GET /api/neurons/:model/:layer/:neuron
// e.g. /api/neurons/qwen3-8b/L9/n7601
func (s *Server) NeuronLookupHandler(c *gin.Context) {
	model := c.Param("model")
	layerTok := c.Param("layer")
	neuronTok := c.Param("neuron")
	id, err := joinNeuronPath(layerTok, neuronTok)
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	rec, ok, err := neuroncatalog.LookupWithModelCatalog(model, id, catalogPathForName(model))
	if err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": err.Error()})
		return
	}
	if !ok {
		c.JSON(http.StatusNotFound, gin.H{"error": "neuron not found"})
		return
	}
	c.JSON(http.StatusOK, gin.H{
		"model":               rec.Model,
		"id":                  rec.ID(),
		"layer":               rec.Layer,
		"n":                   rec.N,
		"sign":                rec.Sign,
		"label":               rec.Label,
		"peak_raw":            rec.PeakRaw,
		"written_length":      rec.WrittenLength,
		"status":              rec.Status,
		"span":                rec.Span,
		"architecture":        rec.Architecture,
		"block_count":         rec.BlockCount,
		"embedding_length":    rec.EmbeddingLen,
		"feed_forward_length": rec.FeedForward,
		"source_url":          rec.SourceURL,
	})
}

func catalogPathForName(modelName string) string {
	modelName = strings.TrimSpace(modelName)
	if modelName == "" {
		return ""
	}
	m, err := GetModel(modelName)
	if err != nil {
		return ""
	}
	return neuronCatalogPath(m)
}

func joinNeuronPath(layerTok, neuronTok string) (string, error) {
	layerTok = strings.TrimSpace(layerTok)
	neuronTok = strings.TrimSpace(neuronTok)
	if layerTok == "" || neuronTok == "" {
		return "", fmt.Errorf("layer and neuron path segments are required")
	}
	// Accept L9 / n7601 or bare 9 / 7601.
	layerStr := strings.TrimPrefix(strings.TrimPrefix(layerTok, "L"), "l")
	nStr := strings.TrimPrefix(strings.TrimPrefix(neuronTok, "N"), "n")
	layer, err := strconv.Atoi(layerStr)
	if err != nil {
		return "", fmt.Errorf("bad layer %q", layerTok)
	}
	n, err := strconv.Atoi(nStr)
	if err != nil {
		return "", fmt.Errorf("bad neuron %q", neuronTok)
	}
	return api.FormatNeuronID(layer, n), nil
}
