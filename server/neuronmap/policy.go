package neuronmap

import (
	"fmt"
	"strings"
)

// Policy is the ZEROLLAMA_NEURON_MAP gate.
// Disabled refuses mapping. Enabled with an empty Models list allows any model.
// A non-empty list allows only those names (tag, or family prefix such as qwen3).
type Policy struct {
	Enabled bool
	Models  []string
}

// ParsePolicy reads ZEROLLAMA_NEURON_MAP.
// Empty, 0, false, off: disabled.
// 1, true, on, all: enabled for every model.
// Otherwise a comma- or whitespace-separated allowlist.
func ParsePolicy(raw string) Policy {
	s := strings.TrimSpace(raw)
	switch strings.ToLower(s) {
	case "", "0", "false", "off", "no":
		return Policy{}
	case "1", "true", "on", "yes", "all":
		return Policy{Enabled: true}
	}
	var models []string
	for _, part := range strings.FieldsFunc(s, func(r rune) bool {
		return r == ',' || r == ' ' || r == '\n' || r == '\t'
	}) {
		part = strings.TrimSpace(part)
		if part != "" {
			models = append(models, part)
		}
	}
	if len(models) == 0 {
		return Policy{}
	}
	return Policy{Enabled: true, Models: models}
}

// Allows reports whether model may be mapped under this policy.
func (p Policy) Allows(model string) bool {
	if !p.Enabled {
		return false
	}
	if len(p.Models) == 0 {
		return true
	}
	model = strings.ToLower(strings.TrimSpace(model))
	name := model
	if i := strings.LastIndex(model, "/"); i >= 0 {
		name = model[i+1:]
	}
	for _, entry := range p.Models {
		entry = strings.ToLower(strings.TrimSpace(entry))
		if entry == "" {
			continue
		}
		if model == entry || name == entry {
			return true
		}
		if strings.HasPrefix(name, entry+":") || strings.HasPrefix(model, entry+":") {
			return true
		}
	}
	return false
}

// Check returns a user-facing error when mapping model is refused.
func (p Policy) Check(model string) error {
	if !p.Enabled {
		return fmt.Errorf("neuron mapping is off; set ZEROLLAMA_NEURON_MAP=1 or a comma-separated model list")
	}
	if !p.Allows(model) {
		return fmt.Errorf("neuron mapping is not enabled for %q (allowed: %s)", model, strings.Join(p.Models, ", "))
	}
	return nil
}

// SelectModels picks the models a map command should run.
// An explicit list (positional arg and --models) must each be allowed.
// With no explicit list, a policy allowlist is the set to map.
// An unrestricted policy (ZEROLLAMA_NEURON_MAP=1) still requires a named model.
func SelectModels(p Policy, explicit []string) ([]string, error) {
	if !p.Enabled {
		return nil, p.Check("")
	}
	seen := map[string]struct{}{}
	var out []string
	add := func(m string) error {
		m = strings.TrimSpace(m)
		if m == "" {
			return nil
		}
		if err := p.Check(m); err != nil {
			return err
		}
		key := strings.ToLower(m)
		if _, ok := seen[key]; ok {
			return nil
		}
		seen[key] = struct{}{}
		out = append(out, m)
		return nil
	}
	if len(explicit) == 0 {
		if len(p.Models) == 0 {
			return nil, fmt.Errorf("name a model, or set ZEROLLAMA_NEURON_MAP to a model list")
		}
		for _, m := range p.Models {
			if err := add(m); err != nil {
				return nil, err
			}
		}
		return out, nil
	}
	for _, m := range explicit {
		for _, part := range strings.Split(m, ",") {
			if err := add(part); err != nil {
				return nil, err
			}
		}
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("name a model, or set ZEROLLAMA_NEURON_MAP to a model list")
	}
	return out, nil
}
