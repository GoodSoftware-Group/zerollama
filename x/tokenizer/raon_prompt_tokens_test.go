package tokenizer

import (
	"os"
	"testing"
)

func TestRaonChatPromptTokens(t *testing.T) {
	dir := os.Getenv("RAON_DIR")
	if dir == "" {
		t.Skip("RAON_DIR unset")
	}
	data, err := os.ReadFile(dir + "/tokenizer.json")
	if err != nil {
		t.Fatal(err)
	}
	cfg, _ := os.ReadFile(dir + "/tokenizer_config.json")
	gen, _ := os.ReadFile(dir + "/generation_config.json")
	spec, _ := os.ReadFile(dir + "/special_tokens_map.json")
	model, _ := os.ReadFile(dir + "/config.json")
	tok, err := LoadFromBytesWithConfig(data, &TokenizerConfig{
		TokenizerConfigJSON:  cfg,
		GenerationConfigJSON: gen,
		SpecialTokensMapJSON: spec,
		ConfigJSON:           model,
	})
	if err != nil {
		t.Fatal(err)
	}
	q := "What is the capital of France? Answer in one short English sentence.\n\nKeep the reply concise; the remaining output budget is tight."
	prompt := "<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n<think></think>\n\n"
	ids := tok.Encode(prompt, tok.AddBOS())
	if len(ids) != 32 {
		t.Fatalf("count=%d addBOS=%v ids=%v", len(ids), tok.AddBOS(), ids)
	}
	if tok.Decode(ids) != prompt && !tok.AddBOS() {
		t.Fatalf("decode=%q", tok.Decode(ids))
	}
}
