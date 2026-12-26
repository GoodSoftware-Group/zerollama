package api

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/fnv"
	"math"
	"sort"
	"strconv"
	"strings"
)

const MaxNeuronPushes = 8

// ExpertShared is the shared-expert address on MoE files with ffn_down_shexp.
const ExpertShared = -1

const (
	NeuronModeAdd = "add"
	NeuronModeMul = "mul"

	DoseUnitLength   = "length"
	DoseUnitResidual = "residual"
)

// NeuronPush is one MLP-channel residual steer for a chat/generate request.
// For mode add (default), raw is the activation offset: residual gains
// raw * W_down[:, n]. For mode mul, raw is the pre-down scale factor
// (1 leaves the channel, 0 silences it).
// Expert nil means a dense channel. Expert 0 is a real routed expert.
// ExpertShared (-1) is the shared expert.
type NeuronPush struct {
	Layer    int      `json:"layer"`
	Expert   *int     `json:"expert,omitempty"`
	N        int      `json:"n"`
	Raw      float32  `json:"raw"`
	Mode     string   `json:"mode,omitempty"`
	Dose     *float32 `json:"dose,omitempty"`
	DoseUnit string   `json:"dose_unit,omitempty"`
	ID       string   `json:"id,omitempty"`
	Label    string   `json:"label,omitempty"`
}

// IsMul reports whether this push scales the live pre-down activation.
func (p NeuronPush) IsMul() bool {
	return strings.EqualFold(strings.TrimSpace(p.Mode), NeuronModeMul)
}

// NeuronPushRequest is the wire form before catalog id resolution.
type NeuronPushRequest struct {
	Layer    *int     `json:"layer,omitempty"`
	Expert   *int     `json:"expert,omitempty"`
	N        *int     `json:"n,omitempty"`
	Raw      *float32 `json:"raw,omitempty"`
	ID       string   `json:"id,omitempty"`
	Mode     string   `json:"mode,omitempty"`
	Dose     *float32 `json:"dose,omitempty"`
	DoseUnit string   `json:"dose_unit,omitempty"`
}

// ParseNeuronPushes validates the options.neurons list before catalog resolution.
// Cap is MaxNeuronPushes after dropping no-ops.
func ParseNeuronPushes(v any) ([]NeuronPushRequest, error) {
	if v == nil {
		return nil, nil
	}
	items, err := coerceAnySlice(v)
	if err != nil {
		return nil, fmt.Errorf("neurons must be an array: %w", err)
	}
	out := make([]NeuronPushRequest, 0, len(items))
	for i, item := range items {
		req, err := parseNeuronPushRequest(item)
		if err != nil {
			return nil, fmt.Errorf("neurons[%d]: %w", i, err)
		}
		mode, unit, err := normalizeNeuronModeUnit(req.Mode, req.DoseUnit, req.Dose != nil)
		if err != nil {
			return nil, fmt.Errorf("neurons[%d]: %w", i, err)
		}
		req.Mode = mode
		req.DoseUnit = unit
		if req.Raw != nil && req.Dose != nil {
			return nil, fmt.Errorf("neurons[%d]: raw and dose conflict; use one", i)
		}
		if mode == NeuronModeMul {
			if req.Dose == nil {
				return nil, fmt.Errorf("neurons[%d]: mode mul requires dose", i)
			}
			if *req.Dose == 1 {
				continue
			}
		} else {
			if req.Dose != nil && *req.Dose == 0 {
				continue
			}
			if req.Raw != nil && *req.Raw == 0 && strings.TrimSpace(req.ID) == "" && req.Dose == nil {
				continue
			}
		}
		out = append(out, req)
	}
	if len(out) > MaxNeuronPushes {
		return nil, fmt.Errorf("neurons has %d entries; max is %d", len(out), MaxNeuronPushes)
	}
	return out, nil
}

func normalizeNeuronModeUnit(mode, unit string, hasDose bool) (string, string, error) {
	m := strings.TrimSpace(strings.ToLower(mode))
	switch m {
	case "", NeuronModeAdd:
		m = NeuronModeAdd
	case NeuronModeMul:
		// ok
	default:
		return "", "", fmt.Errorf("mode %q is not supported; use add, mul, or omit", mode)
	}
	u := strings.TrimSpace(strings.ToLower(unit))
	if m == NeuronModeMul {
		return m, "", nil
	}
	switch u {
	case "", DoseUnitLength:
		u = DoseUnitLength
	case DoseUnitResidual:
		// ok
	default:
		return "", "", fmt.Errorf("dose_unit %q is not supported; use length, residual, or omit", unit)
	}
	if !hasDose {
		u = ""
	}
	return m, u, nil
}

func parseNeuronPushRequest(v any) (NeuronPushRequest, error) {
	m, ok := v.(map[string]any)
	if !ok {
		// json.Unmarshal may produce map[string]interface{} already; also accept typed maps from tests.
		if typed, ok := v.(NeuronPushRequest); ok {
			return typed, nil
		}
		return NeuronPushRequest{}, fmt.Errorf("must be an object")
	}
	var req NeuronPushRequest
	if id, ok := m["id"]; ok && id != nil {
		s, ok := id.(string)
		if !ok {
			return NeuronPushRequest{}, fmt.Errorf("id must be a string")
		}
		req.ID = strings.TrimSpace(s)
	}
	if mode, ok := m["mode"]; ok && mode != nil {
		s, ok := mode.(string)
		if !ok {
			return NeuronPushRequest{}, fmt.Errorf("mode must be a string")
		}
		req.Mode = s
	}
	if unit, ok := m["dose_unit"]; ok && unit != nil {
		s, ok := unit.(string)
		if !ok {
			return NeuronPushRequest{}, fmt.Errorf("dose_unit must be a string")
		}
		req.DoseUnit = s
	}
	if layer, ok := m["layer"]; ok && layer != nil {
		n, err := coerceWholeInt(layer)
		if err != nil {
			return NeuronPushRequest{}, fmt.Errorf("layer: %w", err)
		}
		req.Layer = &n
	}
	if expert, ok := m["expert"]; ok && expert != nil {
		n, err := coerceWholeInt(expert)
		if err != nil {
			return NeuronPushRequest{}, fmt.Errorf("expert: %w", err)
		}
		req.Expert = &n
	}
	if neuron, ok := m["n"]; ok && neuron != nil {
		n, err := coerceWholeInt(neuron)
		if err != nil {
			return NeuronPushRequest{}, fmt.Errorf("n: %w", err)
		}
		req.N = &n
	}
	if raw, ok := m["raw"]; ok && raw != nil {
		f, ok := coerceFloat64(raw)
		if !ok {
			return NeuronPushRequest{}, fmt.Errorf("raw must be a number")
		}
		r := float32(f)
		req.Raw = &r
	}
	if dose, ok := m["dose"]; ok && dose != nil {
		f, ok := coerceFloat64(dose)
		if !ok {
			return NeuronPushRequest{}, fmt.Errorf("dose must be a number")
		}
		d := float32(f)
		req.Dose = &d
	}
	return req, nil
}

func coerceAnySlice(v any) ([]any, error) {
	switch t := v.(type) {
	case []any:
		return t, nil
	case []NeuronPushRequest:
		out := make([]any, len(t))
		for i := range t {
			out[i] = t[i]
		}
		return out, nil
	default:
		return nil, fmt.Errorf("got %T", v)
	}
}

func coerceWholeInt(v any) (int, error) {
	switch n := v.(type) {
	case int:
		return n, nil
	case int32:
		return int(n), nil
	case int64:
		return int(n), nil
	case float64:
		if math.Trunc(n) != n {
			return 0, fmt.Errorf("must be an integer")
		}
		return int(n), nil
	case float32:
		if float32(math.Trunc(float64(n))) != n {
			return 0, fmt.Errorf("must be an integer")
		}
		return int(n), nil
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			return 0, fmt.Errorf("must be an integer")
		}
		return int(i), nil
	case string:
		i, err := strconv.ParseInt(strings.TrimSpace(n), 10, 64)
		if err != nil {
			return 0, fmt.Errorf("must be an integer")
		}
		return int(i), nil
	default:
		return 0, fmt.Errorf("must be an integer")
	}
}

// NeuronSteerHash is a stable fingerprint of resolved pushes for KV slot matching.
// Empty pushes hash to 0. The effect is mode + address + value: add uses the
// resolved raw; mul keeps the factor even when it is 0 (silence). dose_unit is
// not hashed so two units that resolve to the same raw share a slot.
func NeuronSteerHash(pushes []NeuronPush) uint64 {
	if len(pushes) == 0 {
		return 0
	}
	type key struct {
		mode   byte
		layer  int
		expert *int
		n      int
		value  uint32
	}
	keys := make([]key, 0, len(pushes))
	for _, p := range pushes {
		mode := byte(0) // add
		if p.IsMul() {
			mode = 1
		} else if p.Raw == 0 {
			continue
		}
		var exp *int
		if p.Expert != nil {
			e := *p.Expert
			exp = &e
		}
		keys = append(keys, key{mode: mode, layer: p.Layer, expert: exp, n: p.N, value: math.Float32bits(p.Raw)})
	}
	if len(keys) == 0 {
		return 0
	}
	sort.Slice(keys, func(i, j int) bool {
		if keys[i].mode != keys[j].mode {
			return keys[i].mode < keys[j].mode
		}
		if keys[i].layer != keys[j].layer {
			return keys[i].layer < keys[j].layer
		}
		ei, ej := keys[i].expert != nil, keys[j].expert != nil
		if ei != ej {
			return !ei && ej // dense before expert when comparing presence
		}
		if ei && ej && *keys[i].expert != *keys[j].expert {
			return *keys[i].expert < *keys[j].expert
		}
		if keys[i].n != keys[j].n {
			return keys[i].n < keys[j].n
		}
		return keys[i].value < keys[j].value
	})
	h := fnv.New64a()
	var dense [13]byte
	var withExp [17]byte
	for _, k := range keys {
		if k.expert == nil {
			dense[0] = k.mode
			binary.LittleEndian.PutUint32(dense[1:5], uint32(k.layer))
			binary.LittleEndian.PutUint32(dense[5:9], uint32(k.n))
			binary.LittleEndian.PutUint32(dense[9:13], k.value)
			_, _ = h.Write(dense[:])
			continue
		}
		withExp[0] = k.mode
		binary.LittleEndian.PutUint32(withExp[1:5], uint32(k.layer))
		binary.LittleEndian.PutUint32(withExp[5:9], uint32(*k.expert))
		binary.LittleEndian.PutUint32(withExp[9:13], uint32(k.n))
		binary.LittleEndian.PutUint32(withExp[13:17], k.value)
		_, _ = h.Write(withExp[:])
	}
	return h.Sum64()
}

// FormatNeuronID returns L{layer}.N{n} for a dense address.
func FormatNeuronID(layer, n int) string {
	return FormatNeuronAddress(layer, nil, n)
}

// FormatNeuronAddress returns L{layer}.N{n}, L{layer}.E{e}.N{n}, or L{layer}.S.N{n}.
func FormatNeuronAddress(layer int, expert *int, n int) string {
	if expert == nil {
		return fmt.Sprintf("L%d.N%d", layer, n)
	}
	if *expert == ExpertShared {
		return fmt.Sprintf("L%d.S.N%d", layer, n)
	}
	return fmt.Sprintf("L%d.E%d.N%d", layer, *expert, n)
}

// ParseNeuronID parses a dense L9.N7601 id (case-insensitive L/N).
func ParseNeuronID(id string) (layer, n int, err error) {
	layer, expert, n, err := ParseNeuronAddress(id)
	if err != nil {
		return 0, 0, err
	}
	if expert != nil {
		return 0, 0, fmt.Errorf("id %q is an expert address; use ParseNeuronAddress", id)
	}
	return layer, n, nil
}

// ParseNeuronAddress parses L9.N7601, L9.E3.N7601, or L9.S.N7601.
func ParseNeuronAddress(id string) (layer int, expert *int, n int, err error) {
	s := strings.TrimSpace(id)
	if s == "" {
		return 0, nil, 0, fmt.Errorf("empty id")
	}
	parts := strings.Split(strings.ToUpper(s), ".")
	switch len(parts) {
	case 2:
		if !strings.HasPrefix(parts[0], "L") || !strings.HasPrefix(parts[1], "N") {
			return 0, nil, 0, fmt.Errorf("id %q must look like L9.N7601", id)
		}
		layer, err = strconv.Atoi(parts[0][1:])
		if err != nil {
			return 0, nil, 0, fmt.Errorf("id %q: bad layer", id)
		}
		n, err = strconv.Atoi(parts[1][1:])
		if err != nil {
			return 0, nil, 0, fmt.Errorf("id %q: bad neuron index", id)
		}
		if layer < 0 || n < 0 {
			return 0, nil, 0, fmt.Errorf("id %q: layer and n must be non-negative", id)
		}
		return layer, nil, n, nil
	case 3:
		if !strings.HasPrefix(parts[0], "L") || !strings.HasPrefix(parts[2], "N") {
			return 0, nil, 0, fmt.Errorf("id %q must look like L9.E3.N7601 or L9.S.N7601", id)
		}
		layer, err = strconv.Atoi(parts[0][1:])
		if err != nil {
			return 0, nil, 0, fmt.Errorf("id %q: bad layer", id)
		}
		n, err = strconv.Atoi(parts[2][1:])
		if err != nil {
			return 0, nil, 0, fmt.Errorf("id %q: bad neuron index", id)
		}
		if layer < 0 || n < 0 {
			return 0, nil, 0, fmt.Errorf("id %q: layer and n must be non-negative", id)
		}
		mid := parts[1]
		if mid == "S" {
			e := ExpertShared
			return layer, &e, n, nil
		}
		if !strings.HasPrefix(mid, "E") {
			return 0, nil, 0, fmt.Errorf("id %q must look like L9.E3.N7601 or L9.S.N7601", id)
		}
		e, err := strconv.Atoi(mid[1:])
		if err != nil {
			return 0, nil, 0, fmt.Errorf("id %q: bad expert", id)
		}
		if e < 0 {
			return 0, nil, 0, fmt.Errorf("id %q: expert must be non-negative (use S for shared)", id)
		}
		return layer, &e, n, nil
	default:
		return 0, nil, 0, fmt.Errorf("id %q must look like L9.N7601, L9.E3.N7601, or L9.S.N7601", id)
	}
}
