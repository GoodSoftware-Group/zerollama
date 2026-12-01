package parsers

import (
	"testing"

	"github.com/ollama/ollama/api"
)

func TestInklingParserSplitsAnswerFromThinking(t *testing.T) {
	p := &InklingParser{}
	p.Init(nil, nil, &api.ThinkValue{Value: false})
	content, thinking, _, err := p.Add("<|message_model|><|content_thinking|>The capital is Paris.<|end_message|><|message_model|><|content_text|>The capital of France is Paris.", true)
	if err != nil {
		t.Fatal(err)
	}
	if thinking != "The capital is Paris." {
		t.Fatalf("thinking = %q", thinking)
	}
	if content != "The capital of France is Paris." {
		t.Fatalf("content = %q", content)
	}
}

func TestInklingParserPlainAnswer(t *testing.T) {
	p := &InklingParser{}
	p.Init(nil, nil, nil)
	content, thinking, _, err := p.Add("The capital of France is Paris.", true)
	if err != nil {
		t.Fatal(err)
	}
	if thinking != "" || content != "The capital of France is Paris." {
		t.Fatalf("content=%q thinking=%q", content, thinking)
	}
}

func TestInklingParserStreamsPartialTags(t *testing.T) {
	p := &InklingParser{}
	p.Init(nil, nil, nil)
	content, thinking, _, err := p.Add("<|content_te", false)
	if err != nil {
		t.Fatal(err)
	}
	if content != "" || thinking != "" {
		t.Fatalf("partial tag leaked content=%q thinking=%q", content, thinking)
	}
	content, thinking, _, err = p.Add("xt|>Paris.", true)
	if err != nil {
		t.Fatal(err)
	}
	if content != "Paris." || thinking != "" {
		t.Fatalf("content=%q thinking=%q", content, thinking)
	}
}
