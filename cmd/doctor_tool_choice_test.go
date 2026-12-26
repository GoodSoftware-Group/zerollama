package cmd

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestDoctorCheckToolChoiceRelevance_WrongTool(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"message": map[string]any{
				"content": "",
				"tool_calls": []any{
					map[string]any{"function": map[string]any{"name": "get_weather"}},
				},
			},
		})
	}))
	t.Cleanup(srv.Close)
	c := doctorCheckToolChoiceRelevance(srv.URL, doctorLoadedModel{Name: "m", SupportsTools: true})
	if c.Status != "warn" || !strings.Contains(c.Detail, "173") {
		t.Fatalf("%+v", c)
	}
}

func TestDoctorCheckToolChoiceRelevance_Skip(t *testing.T) {
	c := doctorCheckToolChoiceRelevance("http://127.0.0.1:1", doctorLoadedModel{Name: "m"})
	if c.Status != "ok" || !strings.Contains(c.Detail, "skipped") {
		t.Fatalf("%+v", c)
	}
}
