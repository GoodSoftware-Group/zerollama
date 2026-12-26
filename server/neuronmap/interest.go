package neuronmap

import (
	"fmt"
	"os"
	"strings"

	"github.com/ollama/ollama/api"
)

// LoadInterest parses ZEROLLAMA_NEURON_MAP_NEURONS.
// Empty means no neuron focus (the map falls back to seed addresses, or a layer sweep).
// A list is comma-, space-, or newline-separated L9.N7601 ids.
// @path or a path to an existing file reads the same list from disk.
func LoadInterest(raw string) ([]Candidate, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, nil
	}
	if strings.HasPrefix(raw, "@") {
		return loadInterestFile(strings.TrimSpace(strings.TrimPrefix(raw, "@")))
	}
	if !strings.Contains(raw, ",") && !strings.ContainsAny(strings.ToUpper(raw), "LN:") {
		if st, err := os.Stat(raw); err == nil && !st.IsDir() {
			return loadInterestFile(raw)
		}
	}
	return ParseNeuronList(normalizeNeuronList(raw))
}

func loadInterestFile(path string) ([]Candidate, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("neuron interest file: %w", err)
	}
	text := stripInterestComments(string(b))
	cands, err := ParseNeuronList(normalizeNeuronList(text))
	if err != nil {
		return nil, fmt.Errorf("neuron interest file %s: %w", path, err)
	}
	return cands, nil
}

func stripInterestComments(s string) string {
	var lines []string
	for _, line := range strings.Split(s, "\n") {
		if i := strings.Index(line, "#"); i >= 0 {
			line = line[:i]
		}
		lines = append(lines, line)
	}
	return strings.Join(lines, "\n")
}

func normalizeNeuronList(s string) string {
	s = strings.ReplaceAll(s, "\n", ",")
	s = strings.ReplaceAll(s, "\t", ",")
	s = strings.ReplaceAll(s, " ", ",")
	return s
}

func candidateKey(c Candidate) string {
	if c.Expert == nil {
		return fmt.Sprintf("%d:%d", c.Layer, c.N)
	}
	return fmt.Sprintf("%d:e%d:%d", c.Layer, *c.Expert, c.N)
}

func formatCandidate(c Candidate) string {
	return api.FormatNeuronAddress(c.Layer, c.Expert, c.N)
}

// SelectNeurons chooses the channels a map run will calibrate.
// configured is ZEROLLAMA_NEURON_MAP_NEURONS. explicit is --neurons.
// A layer sweep (--sample / --all) is the other end and is refused while either list is set.
// An explicit list must be a subset of the configured list when one is set.
// layer >= 0 keeps only that layer of the chosen list.
// A nil result with a nil error means "no focus list" (seed addresses).
func SelectNeurons(configured, explicit []Candidate, layer int, sweep bool) ([]Candidate, error) {
	if sweep {
		if len(configured) > 0 || len(explicit) > 0 {
			return nil, fmt.Errorf("--sample/--all walks a layer; leave ZEROLLAMA_NEURON_MAP_NEURONS and --neurons empty to use it")
		}
		return nil, nil
	}
	base := configured
	if len(explicit) > 0 {
		if len(configured) == 0 {
			base = explicit
		} else {
			allow := make(map[string]Candidate, len(configured))
			for _, c := range configured {
				allow[candidateKey(c)] = c
			}
			picked := make([]Candidate, 0, len(explicit))
			for _, e := range explicit {
				c, ok := allow[candidateKey(e)]
				if !ok {
					return nil, fmt.Errorf("neuron %s is not in ZEROLLAMA_NEURON_MAP_NEURONS", formatCandidate(e))
				}
				if e.Label != "" {
					c.Label = e.Label
				}
				picked = append(picked, c)
			}
			base = picked
		}
	}
	if layer >= 0 && len(base) > 0 {
		filtered := make([]Candidate, 0, len(base))
		for _, c := range base {
			if c.Layer == layer {
				filtered = append(filtered, c)
			}
		}
		if len(filtered) == 0 {
			return nil, fmt.Errorf("no interested neurons in layer %d", layer)
		}
		base = filtered
	}
	return base, nil
}
