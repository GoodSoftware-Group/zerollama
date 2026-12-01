package renderers

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const raonToolSuffix = "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>"

// RaonRenderer is the text-only ChatML template for Raon-1-mini.
type RaonRenderer struct{}

func (r *RaonRenderer) LeadingBOS() string { return "" }

func (r *RaonRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false, true}, Default: false}
}

func (r *RaonRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if len(messages) == 0 {
		return "", fmt.Errorf("no messages provided")
	}
	var sb strings.Builder
	if len(tools) > 0 {
		sb.WriteString("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for _, tool := range tools {
			sb.WriteByte('\n')
			encoded, err := json.Marshal(tool)
			if err != nil {
				return "", err
			}
			sb.Write(encoded)
		}
		sb.WriteString("\n</tools>")
		sb.WriteString(raonToolSuffix)
		if messages[0].Role == "system" {
			if content := strings.TrimSpace(messages[0].Content); content != "" {
				sb.WriteString("\n\n" + content)
			}
		}
		sb.WriteString("<|im_end|>\n")
	} else if messages[0].Role == "system" {
		sb.WriteString("<|im_start|>system\n" + strings.TrimSpace(messages[0].Content) + "<|im_end|>\n")
	}

	for i, message := range messages {
		content := strings.TrimSpace(message.Content)
		switch message.Role {
		case "system":
			if i == 0 {
				continue
			}
			sb.WriteString("<|im_start|>system\n" + content + "<|im_end|>\n")
		case "user":
			sb.WriteString("<|im_start|>user\n" + content + "<|im_end|>\n")
		case "assistant":
			body, err := raonAssistantBody(message, content)
			if err != nil {
				return "", err
			}
			sb.WriteString("<|im_start|>assistant\n" + body + "\n")
		case "tool":
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<|im_start|>user")
			}
			sb.WriteString("\n<tool_response>\n" + content + "\n</tool_response>")
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				sb.WriteString("<|im_end|>\n")
			}
		default:
			return "", fmt.Errorf("unexpected message role %q", message.Role)
		}
	}

	sb.WriteString("<|im_start|>assistant\n")
	if think != nil && think.Bool() {
		sb.WriteString("<think>\n")
	} else {
		sb.WriteString("<think></think>\n\n")
	}
	return sb.String(), nil
}

func raonAssistantBody(message api.Message, content string) (string, error) {
	reasoning := message.Thinking
	if reasoning == "" && strings.HasPrefix(content, "<think>") && strings.Contains(content, "</think>") {
		parts := strings.SplitN(content, "</think>", 2)
		reasoning = strings.Trim(parts[0][len("<think>"):], "\n")
		content = strings.TrimLeft(parts[1], "\n")
	}
	var sb strings.Builder
	if strings.TrimSpace(reasoning) != "" {
		sb.WriteString("<think>\n" + strings.TrimSpace(reasoning) + "\n</think>\n\n")
	} else {
		sb.WriteString("<think></think>\n\n")
	}
	sb.WriteString(content)
	for i, call := range message.ToolCalls {
		name := call.Function.Name
		if i == 0 {
			if strings.TrimSpace(content) != "" {
				sb.WriteString("\n\n<tool_call>\n<function=" + name + ">\n")
			} else {
				sb.WriteString("<tool_call>\n<function=" + name + ">\n")
			}
		} else {
			sb.WriteString("\n<tool_call>\n<function=" + name + ">\n")
		}
		for key, value := range call.Function.Arguments.All() {
			sb.WriteString("<parameter=" + key + ">\n")
			if s, ok := value.(string); ok {
				sb.WriteString(s)
			} else {
				encoded, err := json.Marshal(value)
				if err != nil {
					return "", err
				}
				sb.Write(encoded)
			}
			sb.WriteString("\n</parameter>\n")
		}
		sb.WriteString("</function>\n</tool_call>")
	}
	sb.WriteString("<|im_end|>")
	return sb.String(), nil
}
