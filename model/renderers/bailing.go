package renderers

import (
	"encoding/json"
	"fmt"
	"strings"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/types/model"
)

const bailingToolPreamble = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>"

const bailingToolSuffix = "\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the parameters required by the function, also point it out.\nIf you need to use a function, for each function call, output the function name and arguments within the following XML format:\n<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n"

// BailingRenderer is the Bailing V3 / Ling chat template.
type BailingRenderer struct{}

func (r *BailingRenderer) LeadingBOS() string { return "" }

func (r *BailingRenderer) Thinking() *model.Thinking {
	return &model.Thinking{Values: []any{false, true}, Default: false}
}

func (r *BailingRenderer) Render(messages []api.Message, tools []api.Tool, think *api.ThinkValue) (string, error) {
	if len(messages) == 0 {
		return "", fmt.Errorf("no messages provided")
	}
	thinkingOn := think != nil && think.Bool()
	instruction := "detailed thinking off"
	if thinkingOn {
		instruction = "detailed thinking on"
	}

	var sb strings.Builder
	sb.WriteString("<role>SYSTEM</role>")
	hasInstruction := false
	if messages[0].Role == "system" {
		system := lingContent(messages[0])
		if strings.Contains(system, "detailed thinking on") || strings.Contains(system, "detailed thinking off") {
			hasInstruction = true
		}
		sb.WriteString(system)
		if (len(tools) > 0 || !hasInstruction) && system != "" && !strings.HasSuffix(system, "\n") {
			sb.WriteByte('\n')
		}
	}
	if len(tools) > 0 {
		sb.WriteString(bailingToolPreamble)
		for _, tool := range tools {
			sb.WriteByte('\n')
			encoded, err := json.Marshal(tool)
			if err != nil {
				return "", err
			}
			sb.Write(encoded)
		}
		sb.WriteString(bailingToolSuffix)
	}
	if !hasInstruction {
		sb.WriteString(instruction)
	}
	sb.WriteString("<|role_end|>")

	for i, message := range messages {
		switch message.Role {
		case "system":
			if i == 0 {
				continue
			}
			sb.WriteString("<role>SYSTEM</role>" + lingContent(message) + "<|role_end|>")
		case "user":
			sb.WriteString("<role>HUMAN</role>" + lingContent(message) + "<|role_end|>")
		case "assistant":
			sb.WriteString(lingAssistant(message))
		case "tool":
			content := lingContent(message)
			if i == 0 || messages[i-1].Role != "tool" {
				sb.WriteString("<role>OBSERVATION</role>")
			}
			sb.WriteString("\n<tool_response>\n" + content + "\n</tool_response>")
			if i == len(messages)-1 || messages[i+1].Role != "tool" {
				sb.WriteString("<|role_end|>")
			}
		default:
			sb.WriteString("<role>" + message.Role + "</role>" + lingContent(message) + "<|role_end|>")
		}
	}

	sb.WriteString("<role>ASSISTANT</role>")
	if thinkingOn {
		sb.WriteString("\n<think>")
	} else {
		sb.WriteString("\n<think></think>")
	}
	return sb.String(), nil
}

func lingContent(message api.Message) string {
	var sb strings.Builder
	if message.Role == "user" || message.Role == "tool" {
		sb.WriteString(strings.Repeat("<|vision_start|><|image_pad|><|vision_end|>", len(message.Images)))
	}
	sb.WriteString(message.Content)
	return sb.String()
}

func lingAssistant(message api.Message) string {
	content := lingContent(message)
	reasoning := message.Thinking
	if reasoning == "" {
		if i := strings.Index(content, "</think>"); i >= 0 {
			head := strings.TrimRight(content[:i], "\n")
			if j := strings.LastIndex(head, "<think>"); j >= 0 {
				head = head[j+len("<think>"):]
			}
			reasoning = strings.TrimLeft(head, "\n")
			content = strings.TrimLeft(content[i+len("</think>"):], "\n")
		}
	}
	var sb strings.Builder
	if reasoning != "" {
		sb.WriteString("<role>ASSISTANT</role>\n<think>" + strings.Trim(reasoning, "\n") + "</think>" + strings.TrimLeft(content, "\n"))
	} else {
		sb.WriteString("<role>ASSISTANT</role>\n<think></think>" + content)
	}
	for i, call := range message.ToolCalls {
		if (i == 0 && content != "") || i > 0 {
			sb.WriteByte('\n')
		}
		sb.WriteString("<tool_call>" + call.Function.Name)
		for key, value := range call.Function.Arguments.All() {
			sb.WriteString("\n<arg_key>" + key + "</arg_key>\n<arg_value>")
			if s, ok := value.(string); ok {
				sb.WriteString(s)
			} else if encoded, err := json.Marshal(value); err == nil {
				sb.Write(encoded)
			}
			sb.WriteString("</arg_value>")
		}
		sb.WriteString("\n</tool_call>")
	}
	sb.WriteString("<|role_end|>")
	return sb.String()
}
