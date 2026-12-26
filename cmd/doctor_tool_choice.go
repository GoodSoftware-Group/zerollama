package cmd

import (
	"fmt"
	"strings"
)

// doctorCheckToolChoiceRelevance covers minefield trap 173: a parseable
// tool_calls object is not proof the model picked the tool the user asked for.
func doctorCheckToolChoiceRelevance(base string, m doctorLoadedModel) doctorCheck {
	const name = "serving trap-173 (valid tool_call ≠ correct tool)"
	if !m.SupportsTools {
		return doctorCheck{
			Name:   name,
			Status: "ok",
			Detail: fmt.Sprintf("%s does not advertise tools — skipped", m.Name),
		}
	}
	resp, err := doctorChatOnce(base, map[string]any{
		"model": m.Name,
		"messages": []map[string]string{
			{"role": "user", "content": "What time is it in Tokyo? Use get_time. Do not call get_weather."},
		},
		"stream": false,
		"tools": []map[string]any{
			{
				"type": "function",
				"function": map[string]any{
					"name":        "get_time",
					"description": "Get the current time for a timezone",
					"parameters": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"timezone": map[string]any{"type": "string"},
						},
						"required": []string{"timezone"},
					},
				},
			},
			{
				"type": "function",
				"function": map[string]any{
					"name":        "get_weather",
					"description": "Get the weather forecast for a city",
					"parameters": map[string]any{
						"type": "object",
						"properties": map[string]any{
							"city": map[string]any{"type": "string"},
						},
						"required": []string{"city"},
					},
				},
			},
		},
		"options": map[string]any{"temperature": 0, "num_predict": 128},
	})
	if err != nil {
		return doctorCheck{Name: name, Status: "warn", Detail: "chat probe failed: " + err.Error()}
	}
	calls := doctorMessageToolCalls(resp)
	if len(calls) == 0 {
		return doctorCheck{
			Name:   name,
			Status: "ok",
			Detail: fmt.Sprintf("no tool_calls (inconclusive for trap 173) on %s", m.Name),
		}
	}
	name0 := doctorFirstToolCallName(calls[0])
	if strings.EqualFold(name0, "get_weather") {
		return doctorCheck{
			Name:    name,
			Status:  "warn",
			Detail:  fmt.Sprintf("asked for get_time but first tool_call is %q on %s (trap 173 — parseable ≠ correct)", name0, m.Name),
			FixHint: "score tool name against the user ask; a valid schema + 200 is not the right tool",
		}
	}
	return doctorCheck{
		Name:   name,
		Status: "ok",
		Detail: fmt.Sprintf("first tool_call=%q (not the distractor) on %s", name0, m.Name),
	}
}

func doctorFirstToolCallName(call any) string {
	m, ok := call.(map[string]any)
	if !ok {
		return ""
	}
	if fn, ok := m["function"].(map[string]any); ok {
		n, _ := fn["name"].(string)
		return n
	}
	n, _ := m["name"].(string)
	return n
}
