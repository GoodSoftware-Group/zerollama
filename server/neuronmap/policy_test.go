package neuronmap

import "testing"

func TestParsePolicy(t *testing.T) {
	if p := ParsePolicy(""); p.Enabled {
		t.Fatal("empty should be off")
	}
	if p := ParsePolicy("0"); p.Enabled {
		t.Fatal("0 should be off")
	}
	p := ParsePolicy("1")
	if !p.Enabled || len(p.Models) != 0 || !p.Allows("qwen3:8b") {
		t.Fatalf("%+v", p)
	}
	p = ParsePolicy("qwen3:8b, qwen3.5")
	if !p.Allows("qwen3:8b") || !p.Allows("Qwen3.5:4b") || p.Allows("llama3:8b") {
		t.Fatalf("allow %+v qwen3.5=%v llama=%v", p.Models, p.Allows("Qwen3.5:4b"), p.Allows("llama3:8b"))
	}
	if !p.Allows("library/qwen3:8b") {
		t.Fatal("namespaced tag of an allowed model should match")
	}
	if !ParsePolicy("qwen3").Allows("library/qwen3:8b") {
		t.Fatal("family prefix should match tags of that model")
	}
	if ParsePolicy("qwen3:8b").Allows("qwen3:4b") {
		t.Fatal("exact tag must not match a different tag")
	}
}

func TestSelectModels(t *testing.T) {
	if _, err := SelectModels(ParsePolicy(""), nil); err == nil {
		t.Fatal("disabled")
	}
	if _, err := SelectModels(ParsePolicy("1"), nil); err == nil {
		t.Fatal("unrestricted still needs a name")
	}
	got, err := SelectModels(ParsePolicy("qwen3:8b,qwen3:4b"), nil)
	if err != nil || len(got) != 2 {
		t.Fatalf("%v %v", got, err)
	}
	got, err = SelectModels(ParsePolicy("qwen3"), []string{"qwen3:8b"})
	if err != nil || len(got) != 1 || got[0] != "qwen3:8b" {
		t.Fatalf("%v %v", got, err)
	}
	if _, err := SelectModels(ParsePolicy("qwen3:8b"), []string{"llama3:8b"}); err == nil {
		t.Fatal("outside allowlist")
	}
}
