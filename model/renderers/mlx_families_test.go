package renderers

import (
	"testing"

	"github.com/google/go-cmp/cmp"

	"github.com/ollama/ollama/api"
)

func TestBailingRaonInklingChatTemplates(t *testing.T) {
	q := "What is the capital of France? Answer in one short English sentence."
	off := &api.ThinkValue{Value: false}
	on := &api.ThinkValue{Value: true}
	user := []api.Message{{Role: "user", Content: q}}
	systemUser := []api.Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: q}}
	turns := []api.Message{
		{Role: "user", Content: "Hi"},
		{Role: "assistant", Content: "Hello.", Thinking: "greet briefly"},
		{Role: "user", Content: q},
	}

	cases := []struct {
		name     string
		renderer string
		messages []api.Message
		think    *api.ThinkValue
		want     string
	}{
		{"ling off", "bailing", user, off, "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>" + q + "<|role_end|><role>ASSISTANT</role>\n<think></think>"},
		{"ling on", "bailing", user, on, "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>" + q + "<|role_end|><role>ASSISTANT</role>\n<think>"},
		{"ling system", "bailing", systemUser, off, "<role>SYSTEM</role>Be brief.\ndetailed thinking off<|role_end|><role>HUMAN</role>" + q + "<|role_end|><role>ASSISTANT</role>\n<think></think>"},
		{"ling turns", "bailing", turns, off, "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>Hi<|role_end|><role>ASSISTANT</role>\n<think>greet briefly</think>Hello.<|role_end|><role>HUMAN</role>" + q + "<|role_end|><role>ASSISTANT</role>\n<think></think>"},
		{"raon off", "raon", user, off, "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"},
		{"raon on", "raon", user, on, "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n"},
		{"raon system", "raon", systemUser, off, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"},
		{"raon turns", "raon", turns, off, "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\ngreet briefly\n</think>\n\nHello.<|im_end|>\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"},
		{"inkling off", "inkling", user, off, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" + q + "<|end_message|>"},
		{"inkling on", "inkling", user, on, "<|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|><|message_user|><|content_text|>" + q + "<|end_message|>"},
		{"inkling system", "inkling", systemUser, off, "<|message_system|><|content_text|>Be brief.<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>" + q + "<|end_message|>"},
		{"inkling turns", "inkling", turns, off, "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Hi<|end_message|><|message_model|><|content_thinking|>greet briefly<|end_message|><|message_model|><|content_text|>Hello.<|end_message|><|content_model_end_sampling|><|message_user|><|content_text|>" + q + "<|end_message|>"},
	}

	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			got, err := RenderWithRenderer(tt.renderer, tt.messages, nil, tt.think)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Fatalf("prompt mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
