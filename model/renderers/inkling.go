package renderers

import (
	"encoding/json"
	"fmt"
	"sort"
	"strconv"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

// Inkling effort names match the checkpoint chat template.
var inklingEffort = map[string]float64{
	"none":    0,
	"minimal": 0.1,
	"low":     0.2,
	"medium":  0.7,
	"high":    0.9,
	"xhigh":   0.99,
	"max":     0.99,
}

// InklingRenderer is the Inkling-2 text chat template.
type InklingRenderer struct{}

func (r *InklingRenderer) LeadingBOS() string { return "" }

func (r *InklingRenderer) Thinking() *model.Thinking {
	return &model.Thinking{
		Values:  []any{false, true, "none", "minimal", "low", "medium", "high", "xhigh", "max"},
		Default: false,
	}
}

func (r *InklingRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	effort, err := inklingEffortNumber(think)
	if err != nil {
		return "", err
	}
	var sb strings.Builder
	if len(tools) > 0 {
		sb.WriteString("<|message_system|>tool_declare<|content_xml|>")
		specs := make([]inklingToolSpec, 0, len(tools))
		for _, tool := range tools {
			fn := tool.Function
			var params any = fn.Parameters
			if fn.Parameters.Type == "" && fn.Parameters.Properties == nil && len(fn.Parameters.Required) == 0 && fn.Parameters.Defs == nil && fn.Parameters.Items == nil {
				params = struct{}{}
			}
			specType := tool.Type
			if specType == "" {
				specType = "function"
			}
			specs = append(specs, inklingToolSpec{
				Description: fn.Description,
				Name:        fn.Name,
				Parameters:  params,
				Type:        specType,
			})
		}
		encoded, err := json.Marshal(specs)
		if err != nil {
			return "", err
		}
		sb.Write(encoded)
		sb.WriteString("<|end_message|>")
	}

	emitted := false
	for _, message := range messages {
		token, ok := inklingRoleToken(message.Role)
		if !ok {
			return "", fmt.Errorf("unknown message role: %s", message.Role)
		}
		if !emitted && message.Role != "system" {
			writeInklingEffort(&sb, effort)
			emitted = true
		}
		if err := writeInklingMessage(&sb, token, message); err != nil {
			return "", err
		}
	}
	if !emitted {
		writeInklingEffort(&sb, effort)
	}
	return sb.String(), nil
}

func inklingRoleToken(role string) (string, bool) {
	switch role {
	case "user":
		return "<|message_user|>", true
	case "assistant":
		return "<|message_model|>", true
	case "system":
		return "<|message_system|>", true
	case "tool":
		return "<|message_tool|>", true
	default:
		return "", false
	}
}

func inklingEffortNumber(think *api.ThinkValue) (float64, error) {
	if think == nil || !think.Bool() {
		return 0, nil
	}
	if think.IsString() {
		key := strings.ToLower(strings.TrimSpace(think.String()))
		n, ok := inklingEffort[key]
		if !ok {
			return 0, fmt.Errorf("unknown reasoning_effort: %s", think.String())
		}
		if n < 0 || n > 0.99 {
			return 0, fmt.Errorf("reasoning_effort must be in [0.0, 0.99]")
		}
		return n, nil
	}
	return 0.9, nil
}

func writeInklingEffort(sb *strings.Builder, n float64) {
	text := "0"
	if n != 0 {
		text = strconv.FormatFloat(n, 'f', -1, 64)
	}
	sb.WriteString("<|message_system|><|content_text|>Thinking effort level: " + text + "<|end_message|>")
}

type inklingToolSpec struct {
	Description string `json:"description"`
	Name        string `json:"name"`
	Parameters  any    `json:"parameters"`
	Type        string `json:"type"`
}

func writeInklingMessage(sb *strings.Builder, roleToken string, message api.Message) error {
	if message.Role == "tool" && message.ToolName != "" {
		roleToken += message.ToolName
	}
	if (message.Role == "user" || message.Role == "tool") && len(message.Images) > 0 {
		for range message.Images {
			sb.WriteString(roleToken + "<|content_image|><|unused_200054|><|end_message|>")
		}
	}
	if message.Role == "assistant" && message.Thinking != "" {
		sb.WriteString(roleToken + "<|content_thinking|>" + message.Thinking + "<|end_message|>")
	}
	emitText := message.Content != "" || !(message.Role == "assistant" && (len(message.ToolCalls) > 0 || message.Thinking != ""))
	if emitText {
		sb.WriteString(roleToken + "<|content_text|>" + message.Content + "<|end_message|>")
	}
	if message.Role == "assistant" {
		for _, call := range message.ToolCalls {
			name := call.Function.Name
			if name == "" {
				return fmt.Errorf("tool call function name must be a string")
			}
			args, err := inklingArgsObject(call.Function.Arguments)
			if err != nil {
				return err
			}
			quoted, err := json.Marshal(name)
			if err != nil {
				return err
			}
			sb.WriteString("<|message_model|>" + name + `<|content_invoke_tool_json|>{"name":` + string(quoted) + `,"args":` + args + "}<|end_message|>")
		}
		sb.WriteString("<|content_model_end_sampling|>")
	}
	return nil
}

func inklingArgsObject(args api.ToolCallFunctionArguments) (string, error) {
	keys := make([]string, 0, args.Len())
	for key := range args.All() {
		keys = append(keys, key)
	}
	sort.Strings(keys)
	var sb strings.Builder
	sb.WriteByte('{')
	for i, key := range keys {
		value, _ := args.Get(key)
		kb, err := json.Marshal(key)
		if err != nil {
			return "", err
		}
		vb, err := json.Marshal(value)
		if err != nil {
			return "", err
		}
		if i > 0 {
			sb.WriteByte(',')
		}
		sb.Write(kb)
		sb.WriteByte(':')
		sb.Write(vb)
	}
	sb.WriteByte('}')
	return sb.String(), nil
}
