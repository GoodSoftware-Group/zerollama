package neuronatlas

import "testing"

func TestRefuseIndexMLX(t *testing.T) {
	err := RefuseIndex(true, "/tmp/x.gguf", "sha256-abc")
	if err == nil || err.Error() == "" {
		t.Fatal("expected MLX refusal")
	}
	if RefuseIndex(false, "", "sha256-abc") == nil {
		t.Fatal("expected empty path refusal")
	}
	if RefuseIndex(false, "/tmp/x.gguf", "") == nil {
		t.Fatal("expected empty digest refusal")
	}
	if err := RefuseIndex(false, "/tmp/x.gguf", "sha256-abc"); err != nil {
		t.Fatal(err)
	}
}
