package neuronatlas

import (
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"testing"

	fsggml "github.com/ollama/ollama/fs/ggml"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func f32Blob(data []float32) []byte {
	raw := make([]byte, len(data)*4)
	for i, v := range data {
		binary.LittleEndian.PutUint32(raw[i*4:], math.Float32bits(v))
	}
	return raw
}

func writeTinyGGUF(t *testing.T, path string, ffnShape []uint64, withExperts bool) {
	t.Helper()
	const embd, ff, vocab = 4, 8, 6
	// ffn_down expected: ne0=ff channels, ne1=embd
	ffnData := make([]float32, int(ffnShape[0])*int(ffnShape[1]))
	for i := range ffnData {
		ffnData[i] = float32(i + 1)
	}
	// token_embd: ne0=embd, ne1=vocab — identity-ish rows
	embData := make([]float32, embd*vocab)
	for id := 0; id < vocab; id++ {
		for d := 0; d < embd; d++ {
			embData[id*embd+d] = float32(id*10 + d)
		}
	}
	// ggml stores row-major along ne0 for each of ne1 rows
	embRaw := make([]float32, embd*vocab)
	for id := 0; id < vocab; id++ {
		for d := 0; d < embd; d++ {
			embRaw[id*embd+d] = embData[id*embd+d]
		}
	}

	ts := []*fsggml.Tensor{
		{
			Name:     "token_embd.weight",
			Kind:     uint32(fsggml.TensorTypeF32),
			Shape:    []uint64{embd, vocab},
			WriterTo: bytes.NewReader(f32Blob(embRaw)),
		},
		{
			Name:     "blk.0.ffn_down.weight",
			Kind:     uint32(fsggml.TensorTypeF32),
			Shape:    ffnShape,
			WriterTo: bytes.NewReader(f32Blob(ffnData)),
		},
	}
	if withExperts {
		ex := make([]float32, 2*3*4)
		ts = append(ts, &fsggml.Tensor{
			Name:     "blk.0.ffn_down_exps.weight",
			Kind:     uint32(fsggml.TensorTypeF32),
			Shape:    []uint64{2, 3, 4},
			WriterTo: bytes.NewReader(f32Blob(ex)),
		})
	}

	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer w.Close()
	kv := fsggml.KV{
		"general.architecture":      "qwen3",
		"general.alignment":         uint32(32),
		"qwen3.block_count":         uint32(1),
		"qwen3.embedding_length":    uint32(embd),
		"qwen3.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens": []string{
			"<pad>",
			"bowl",
			"owl",
			"owlet",
			"▁owl",
			"cat",
		},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		t.Fatal(err)
	}
}

func TestIndexGGUFDenseNormsAndVocab(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	path := filepath.Join(dir, "tiny.gguf")
	writeTinyGGUF(t, path, []uint64{8, 4}, false)

	snap, err := IndexGGUF(IndexOpts{Model: "tiny", Digest: "sha256-aaa", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if !snap.Coverage.Header || !snap.Coverage.DenseFFNDown || !snap.Coverage.Vocab || !snap.Coverage.TokenEmbd {
		t.Fatalf("coverage: %+v", snap.Coverage)
	}
	if snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ff from: %q", snap.Fingerprint.FeedForwardFrom)
	}
	ls := snap.Layers["0"]
	if len(ls.FFNDownNorms) != 8 || ls.FFNDownSkipped != "" {
		t.Fatalf("norms: len=%d skip=%q", len(ls.FFNDownNorms), ls.FFNDownSkipped)
	}
	// Hand-check column 0 of ne0=8,ne1=4 row-major: vals at 0,8,16,24 → 1,9,17,25
	want0 := float32(math.Sqrt(1 + 81 + 289 + 625))
	if math.Abs(float64(ls.FFNDownNorms[0]-want0)) > 1e-3 {
		t.Fatalf("norm0=%v want %v", ls.FFNDownNorms[0], want0)
	}

	hits := LexicalSearch(snap.Vocab, "owl", 10)
	if len(hits) == 0 || hits[0].Token != "owl" {
		t.Fatalf("lexical: %+v", hits)
	}
	for _, h := range hits {
		if h.Token == "bowl" {
			t.Fatal("bowl should not match")
		}
	}

	out, err := WriteFile(snap)
	if err != nil {
		t.Fatal(err)
	}
	got, err := ReadFile(out)
	if err != nil {
		t.Fatal(err)
	}
	if got.Digest != "sha256-aaa" || len(got.Vocab) != 6 {
		t.Fatalf("roundtrip: digest=%s vocab=%d", got.Digest, len(got.Vocab))
	}

	res, err := SearchTokens(snap, path, "owl", 5, true)
	if err != nil {
		t.Fatal(err)
	}
	if res.QueryToken == nil || res.QueryToken.Token != "owl" {
		t.Fatalf("query token: %+v", res.QueryToken)
	}
	if len(res.Cosine) == 0 {
		t.Fatal("expected cosine neighbors")
	}
}

func TestIndexGGUFSwappedAxes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "swap.gguf")
	// swapped: ne0=embd, ne1=ff
	writeTinyGGUF(t, path, []uint64{4, 8}, false)
	snap, err := IndexGGUF(IndexOpts{Model: "swap", Digest: "sha256-swap", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	ls := snap.Layers["0"]
	if ls.FFNDownSkipped != SkipAxisMismatch {
		t.Fatalf("skip=%q norms=%v", ls.FFNDownSkipped, ls.FFNDownNorms)
	}
	if len(ls.FFNDownNorms) != 0 {
		t.Fatalf("expected no norms, got %d", len(ls.FFNDownNorms))
	}
	if snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage should be false")
	}
}

func TestIndexGGUFExpertsListed(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "moe.gguf")
	writeTinyGGUF(t, path, []uint64{8, 4}, true)
	snap, err := IndexGGUF(IndexOpts{Model: "moe", Digest: "sha256-moe", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	ls := snap.Layers["0"]
	if len(ls.ExpertTensors) != 1 || ls.ExpertTensors[0].Name != "blk.0.ffn_down_exps.weight" {
		t.Fatalf("experts: %+v", ls.ExpertTensors)
	}
	if len(ls.ExpertTensors[0].Shape) != 3 {
		t.Fatalf("expert shape: %v", ls.ExpertTensors[0].Shape)
	}
	// dense norms still present; experts do not become a channel index
	if len(ls.FFNDownNorms) != 8 {
		t.Fatalf("dense norms still expected: %d", len(ls.FFNDownNorms))
	}
}

func TestIndexGGUFMaionCoder(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "maion.gguf")
	const embd, ff, vocab = 4, 8, 6
	ffnData := make([]float32, ff*embd)
	ex := make([]float32, 2*3*4)
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.1.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(ffnData))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{2, 3, 4}, WriterTo: bytes.NewReader(f32Blob(ex))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":            "maion-coder",
		"general.alignment":               uint32(32),
		"maion-coder.block_count":         uint32(2),
		"maion-coder.embedding_length":    uint32(embd),
		"maion-coder.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":           []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "maion-coder", Digest: "sha256-maion", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFRWKV7(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "rwkv7.gguf")
	const embd, ff, vocab = 4, 8, 6
	val := make([]float32, ff*embd)
	for i := range val {
		val[i] = float32(i + 1)
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.channel_mix_value.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(val))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":      "rwkv7",
		"general.alignment":         uint32(32),
		"rwkv7.block_count":         uint32(1),
		"rwkv7.embedding_length":    uint32(embd),
		"rwkv7.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":     []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "rwkv7", Digest: "sha256-rwkv7", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	if len(snap.Layers["0"].FFNDownNorms) != ff {
		t.Fatalf("norms: %d", len(snap.Layers["0"].FFNDownNorms))
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFMamba(t *testing.T) {
	for _, arch := range []string{"mamba", "mamba2"} {
		t.Run(arch, func(t *testing.T) {
			dir := t.TempDir()
			path := filepath.Join(dir, arch+".gguf")
			const embd, ff, vocab = 4, 8, 6
			val := make([]float32, ff*embd)
			for i := range val {
				val[i] = float32(i + 1)
			}
			embRaw := make([]float32, embd*vocab)
			ts := []*fsggml.Tensor{
				{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
				{Name: "blk.0.ssm_out.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(val))},
			}
			w, err := os.Create(path)
			if err != nil {
				t.Fatal(err)
			}
			kv := fsggml.KV{
				"general.architecture":     arch,
				"general.alignment":        uint32(32),
				arch + ".block_count":      uint32(1),
				arch + ".embedding_length": uint32(embd),
				arch + ".ssm.inner_size":   uint32(ff),
				"tokenizer.ggml.tokens":    []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
			}
			if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
				w.Close()
				t.Fatal(err)
			}
			w.Close()
			snap, err := IndexGGUF(IndexOpts{Model: arch, Digest: "sha256-" + arch, GGUFPath: path})
			if err != nil {
				t.Fatal(err)
			}
			if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
				t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
			if !snap.Coverage.DenseFFNDown {
				t.Fatal("dense coverage")
			}
			if len(snap.Layers["0"].FFNDownNorms) != ff {
				t.Fatalf("norms: %d", len(snap.Layers["0"].FFNDownNorms))
			}
			if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
				t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
			}
		})
	}
}

func TestIndexGGUFQwenSharedCeiling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "qwen3next.gguf")
	const embd, expW, sharedW, nExpert, vocab = 4, 4, 8, 2, 6
	exp := make([]float32, expW*embd*nExpert)
	shared := make([]float32, sharedW*embd)
	for i := range exp {
		exp[i] = 1
	}
	for i := range shared {
		shared[i] = 1
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{expW, embd, nExpert}, WriterTo: bytes.NewReader(f32Blob(exp))},
		{Name: "blk.0.ffn_down_shexp.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{sharedW, embd}, WriterTo: bytes.NewReader(f32Blob(shared))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":                 "qwen3next",
		"general.alignment":                    uint32(32),
		"qwen3next.block_count":                uint32(1),
		"qwen3next.embedding_length":           uint32(embd),
		"qwen3next.expert_feed_forward_length": uint32(expW),
		"tokenizer.ggml.tokens":                []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "qwen3next", Digest: "sha256-qwen3next", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != sharedW || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
}

func TestIndexGGUFDflashCeiling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "dflash.gguf")
	const embd, expW, sharedW, denseW, nExpert, vocab = 4, 4, 8, 32, 2, 6
	exp := make([]float32, expW*embd*nExpert)
	shared := make([]float32, sharedW*embd)
	dense := make([]float32, denseW*embd)
	for i := range exp {
		exp[i] = 1
	}
	for i := range shared {
		shared[i] = 1
	}
	for i := range dense {
		dense[i] = 1
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{denseW, embd}, WriterTo: bytes.NewReader(f32Blob(dense))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{expW, embd, nExpert}, WriterTo: bytes.NewReader(f32Blob(exp))},
		{Name: "blk.0.ffn_down_shexp.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{sharedW, embd}, WriterTo: bytes.NewReader(f32Blob(shared))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":              "dflash",
		"general.alignment":                 uint32(32),
		"dflash.block_count":                uint32(1),
		"dflash.embedding_length":           uint32(embd),
		"dflash.expert_feed_forward_length": uint32(expW),
		"dflash.feed_forward_length":        uint32(expW),
		"tokenizer.ggml.tokens":             []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "dflash", Digest: "sha256-dflash", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != sharedW || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
}

func TestIndexGGUFGraniteSharedCeiling(t *testing.T) {
	write := func(t *testing.T, arch, name string, kvExtra fsggml.KV, ts []*fsggml.Tensor) *Snapshot {
		t.Helper()
		dir := t.TempDir()
		path := filepath.Join(dir, name)
		w, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		kv := fsggml.KV{
			"general.architecture":  arch,
			"general.alignment":     uint32(32),
			"tokenizer.ggml.tokens": []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
		}
		kv[arch+".block_count"] = uint32(1)
		kv[arch+".embedding_length"] = uint32(4)
		for k, v := range kvExtra {
			kv[k] = v
		}
		if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
			w.Close()
			t.Fatal(err)
		}
		w.Close()
		snap, err := IndexGGUF(IndexOpts{Model: arch, Digest: "sha256-" + arch, GGUFPath: path})
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	const embd, vocab = 4, 6
	emb := func() *fsggml.Tensor {
		return &fsggml.Tensor{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(make([]float32, embd*vocab)))}
	}
	ones := func(name string, shape ...uint64) *fsggml.Tensor {
		n := 1
		for _, d := range shape {
			n *= int(d)
		}
		raw := make([]float32, n)
		for i := range raw {
			raw[i] = 1
		}
		return &fsggml.Tensor{Name: name, Kind: uint32(fsggml.TensorTypeF32), Shape: shape, WriterTo: bytes.NewReader(f32Blob(raw))}
	}
	for _, arch := range []string{"minicpm", "granite"} {
		t.Run(arch+" dense", func(t *testing.T) {
			extra := fsggml.KV{}
			extra[arch+".feed_forward_length"] = uint32(8)
			snap := write(t, arch, arch+"-dense.gguf", extra, []*fsggml.Tensor{emb(), ones("blk.0.ffn_down.weight", 8, embd)})
			if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
				t.Fatalf("dense ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
			if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
				t.Fatalf("dense push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
			}
		})
		t.Run(arch+" routed", func(t *testing.T) {
			extra := fsggml.KV{}
			extra[arch+".expert_feed_forward_length"] = uint32(4)
			extra[arch+".feed_forward_length"] = uint32(4)
			snap := write(t, arch, arch+"-routed.gguf", extra, []*fsggml.Tensor{
				emb(),
				ones("blk.0.ffn_down_exps.weight", 4, embd, 2),
				ones("blk.0.ffn_down_shexp.weight", 8, embd),
			})
			if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
				t.Fatalf("routed ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
			if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
				t.Fatalf("routed push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
			}
		})
		t.Run(arch+" mixed", func(t *testing.T) {
			extra := fsggml.KV{}
			extra[arch+".expert_feed_forward_length"] = uint32(4)
			extra[arch+".feed_forward_length"] = uint32(4)
			snap := write(t, arch, arch+"-mixed.gguf", extra, []*fsggml.Tensor{
				emb(),
				ones("blk.0.ffn_down.weight", 32, embd),
				ones("blk.0.ffn_down_exps.weight", 4, embd, 2),
				ones("blk.0.ffn_down_shexp.weight", 8, embd),
			})
			if snap.Fingerprint.FeedForwardLength != 32 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
				t.Fatalf("mixed ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
		})
	}
}

func TestIndexGGUFDecisionHeadCeiling(t *testing.T) {
	write := func(t *testing.T, arch, name string, kvN uint32, ts []*fsggml.Tensor) *Snapshot {
		t.Helper()
		dir := t.TempDir()
		path := filepath.Join(dir, name)
		w, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		kv := fsggml.KV{
			"general.architecture":  arch,
			"general.alignment":     uint32(32),
			"tokenizer.ggml.tokens": []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(4)
		kv[arch+".feed_forward_length"] = kvN
		if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
			w.Close()
			t.Fatal(err)
		}
		w.Close()
		snap, err := IndexGGUF(IndexOpts{Model: arch, Digest: "sha256-" + arch, GGUFPath: path})
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	const embd, vocab = 4, 6
	emb := func() *fsggml.Tensor {
		return &fsggml.Tensor{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(make([]float32, embd*vocab)))}
	}
	ones := func(name string, shape ...uint64) *fsggml.Tensor {
		n := 1
		for _, d := range shape {
			n *= int(d)
		}
		raw := make([]float32, n)
		for i := range raw {
			raw[i] = 1
		}
		return &fsggml.Tensor{Name: name, Kind: uint32(fsggml.TensorTypeF32), Shape: shape, WriterTo: bytes.NewReader(f32Blob(raw))}
	}
	for _, arch := range []string{"lfm2", "modern-bert"} {
		t.Run(arch+" head", func(t *testing.T) {
			snap := write(t, arch, arch+"-head.gguf", 4, []*fsggml.Tensor{
				emb(),
				ones("blk.0.ffn_down.weight", 4, embd),
				ones("blk.1.ffn_down.weight", 8, embd),
				ones("blk.0.ffn_down_exps.weight", 32, embd, 2),
			})
			if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
				t.Fatalf("head ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
			if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
				t.Fatalf("head push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
			}
		})
		t.Run(arch+" uniform", func(t *testing.T) {
			snap := write(t, arch, arch+"-uniform.gguf", 8, []*fsggml.Tensor{
				emb(),
				ones("blk.0.ffn_down.weight", 8, embd),
				ones("blk.0.ffn_down_exps.weight", 32, embd, 2),
			})
			if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
				t.Fatalf("uniform ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
			}
			if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
				t.Fatalf("uniform push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
			}
		})
	}
}

func TestIndexGGUFOpenELMNemotronCeiling(t *testing.T) {
	write := func(t *testing.T, arch, name string, kvN uint32, ts []*fsggml.Tensor) *Snapshot {
		t.Helper()
		dir := t.TempDir()
		path := filepath.Join(dir, name)
		w, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		kv := fsggml.KV{
			"general.architecture":  arch,
			"general.alignment":     uint32(32),
			"tokenizer.ggml.tokens": []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(4)
		kv[arch+".feed_forward_length"] = kvN
		if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
			w.Close()
			t.Fatal(err)
		}
		w.Close()
		snap, err := IndexGGUF(IndexOpts{Model: arch, Digest: "sha256-" + arch, GGUFPath: path})
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	const embd, vocab = 4, 6
	emb := func() *fsggml.Tensor {
		raw := make([]float32, embd*vocab)
		return &fsggml.Tensor{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(raw))}
	}
	ones := func(name string, shape ...uint64) *fsggml.Tensor {
		n := 1
		for _, d := range shape {
			n *= int(d)
		}
		raw := make([]float32, n)
		for i := range raw {
			raw[i] = 1
		}
		return &fsggml.Tensor{Name: name, Kind: uint32(fsggml.TensorTypeF32), Shape: shape, WriterTo: bytes.NewReader(f32Blob(raw))}
	}
	t.Run("openelm", func(t *testing.T) {
		snap := write(t, "openelm", "openelm.gguf", 4, []*fsggml.Tensor{
			emb(),
			ones("blk.0.ffn_down.weight", 4, embd),
			ones("blk.1.ffn_down.weight", 8, embd),
		})
		if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
		if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
			t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
		}
	})
	t.Run("nemotron_h", func(t *testing.T) {
		snap := write(t, "nemotron_h", "nemotron_h.gguf", 4, []*fsggml.Tensor{
			emb(),
			ones("blk.0.ffn_down.weight", 4, embd),
			ones("blk.1.ssm_out.weight", 8, embd),
		})
		if snap.Fingerprint.FeedForwardLength != 8 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
		if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
			t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
		}
		if len(snap.Layers["1"].FFNDownNorms) != 8 {
			t.Fatalf("ssm norms: %d", len(snap.Layers["1"].FFNDownNorms))
		}
	})
}

func TestIndexGGUFGraniteMoeDenseResidual(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "granitemoe.gguf")
	const embd, ff, vocab = 4, 8, 6
	raw := make([]float32, ff*embd)
	for i := range raw {
		raw[i] = 1
	}
	emb := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(emb))},
		{Name: "blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(raw))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":           "granitemoe",
		"general.alignment":              uint32(32),
		"granitemoe.block_count":         uint32(1),
		"granitemoe.embedding_length":    uint32(embd),
		"granitemoe.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":          []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "granitemoe", Digest: "sha256-granitemoe", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFInkling2Ceiling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "inkling2.gguf")
	const embd, narrow, wide, nExpert, vocab = 4, 4, 8, 2, 6
	narrowVal := make([]float32, narrow*embd*nExpert)
	wideVal := make([]float32, wide*embd*nExpert)
	for i := range narrowVal {
		narrowVal[i] = 1
	}
	for i := range wideVal {
		wideVal[i] = 1
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{narrow, embd, nExpert}, WriterTo: bytes.NewReader(f32Blob(narrowVal))},
		{Name: "blk.1.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{wide, embd, nExpert}, WriterTo: bytes.NewReader(f32Blob(wideVal))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":                "inkling2",
		"general.alignment":                   uint32(32),
		"inkling2.block_count":                uint32(2),
		"inkling2.embedding_length":           uint32(embd),
		"inkling2.expert_feed_forward_length": uint32(narrow),
		"tokenizer.ggml.tokens":               []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "inkling2", Digest: "sha256-inkling2", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != wide || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
}

func TestIndexGGUFGemma4AssistantCeiling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "gemma4-assistant.gguf")
	const embd, wide, narrow, vocab = 4, 8, 4, 6
	wideVal := make([]float32, wide*embd)
	narrowVal := make([]float32, narrow*embd)
	for i := range wideVal {
		wideVal[i] = float32(i + 1)
	}
	for i := range narrowVal {
		narrowVal[i] = float32(i + 1)
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{wide, embd}, WriterTo: bytes.NewReader(f32Blob(wideVal))},
		{Name: "blk.1.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{narrow, embd}, WriterTo: bytes.NewReader(f32Blob(narrowVal))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":                 "gemma4-assistant",
		"general.alignment":                    uint32(32),
		"gemma4-assistant.block_count":         uint32(2),
		"gemma4-assistant.embedding_length":    uint32(embd),
		"gemma4-assistant.feed_forward_length": uint32(narrow),
		"tokenizer.ggml.tokens":                []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "gemma4-assistant", Digest: "sha256-gemma4-assistant", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != wide || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if len(snap.Layers["0"].FFNDownNorms) != wide || len(snap.Layers["1"].FFNDownNorms) != narrow {
		t.Fatalf("norms: layer0 %d layer1 %d", len(snap.Layers["0"].FFNDownNorms), len(snap.Layers["1"].FFNDownNorms))
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFT5(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "t5.gguf")
	const embd, ff, vocab = 4, 8, 6
	dec := make([]float32, ff*embd)
	enc := make([]float32, ff*embd)
	for i := range dec {
		dec[i] = 1
		enc[i] = 10
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "dec.blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(dec))},
		{Name: "enc.blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(enc))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":   "t5",
		"general.alignment":      uint32(32),
		"t5.block_count":         uint32(1),
		"t5.embedding_length":    uint32(embd),
		"t5.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":  []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "t5", Digest: "sha256-t5", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	norms := snap.Layers["0"].FFNDownNorms
	if len(norms) != ff {
		t.Fatalf("norms: %d", len(norms))
	}
	if math.Abs(float64(norms[0]-2)) > 0.01 {
		t.Fatalf("decoder norm: %v", norms[0])
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFT5Encoder(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "t5encoder.gguf")
	const embd, ff, vocab = 4, 8, 6
	dec := make([]float32, ff*embd)
	enc := make([]float32, ff*embd)
	for i := range dec {
		dec[i] = 10
		enc[i] = 1
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "dec.blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(dec))},
		{Name: "enc.blk.0.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(enc))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":          "t5encoder",
		"general.alignment":             uint32(32),
		"t5encoder.block_count":         uint32(1),
		"t5encoder.embedding_length":    uint32(embd),
		"t5encoder.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":         []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "t5encoder", Digest: "sha256-t5encoder", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	norms := snap.Layers["0"].FFNDownNorms
	if len(norms) != ff {
		t.Fatalf("norms: %d", len(norms))
	}
	if math.Abs(float64(norms[0]-2)) > 0.01 {
		t.Fatalf("encoder norm: %v", norms[0])
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFRWKV6(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "rwkv6.gguf")
	const embd, ff, vocab = 4, 8, 6
	val := make([]float32, ff*embd)
	for i := range val {
		val[i] = float32(i + 1)
	}
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.0.channel_mix_value.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(val))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":      "rwkv6",
		"general.alignment":         uint32(32),
		"rwkv6.block_count":         uint32(1),
		"rwkv6.embedding_length":    uint32(embd),
		"rwkv6.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":     []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "rwkv6", Digest: "sha256-rwkv6", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != ff || snap.Fingerprint.FeedForwardFrom != FeedForwardFromKV {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	if len(snap.Layers["0"].FFNDownNorms) != ff {
		t.Fatalf("norms: %d", len(snap.Layers["0"].FFNDownNorms))
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFKimiK3(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "kimi-k3.gguf")
	const embd, ff, shexp, vocab = 4, 8, 12, 6
	ffnData := make([]float32, ff*embd)
	for i := range ffnData {
		ffnData[i] = float32(i + 1)
	}
	sh := make([]float32, shexp*embd)
	ex := make([]float32, 2*3*4)
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.1.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(ffnData))},
		{Name: "blk.0.ffn_down_shexp.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{shexp, embd}, WriterTo: bytes.NewReader(f32Blob(sh))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{2, 3, 4}, WriterTo: bytes.NewReader(f32Blob(ex))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":        "kimi-k3",
		"general.alignment":           uint32(32),
		"kimi-k3.block_count":         uint32(2),
		"kimi-k3.embedding_length":    uint32(embd),
		"kimi-k3.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":       []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "kimi-k3", Digest: "sha256-kimik3", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != shexp || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	if len(snap.Layers["1"].FFNDownNorms) != ff {
		t.Fatalf("norms: %d", len(snap.Layers["1"].FFNDownNorms))
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestIndexGGUFKimiK31(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "kimi-k31.gguf")
	const embd, ff, shexp, vocab = 4, 8, 12, 6
	ffnData := make([]float32, ff*embd)
	for i := range ffnData {
		ffnData[i] = float32(i + 1)
	}
	sh := make([]float32, shexp*embd)
	ex := make([]float32, 2*3*4)
	embRaw := make([]float32, embd*vocab)
	ts := []*fsggml.Tensor{
		{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(embRaw))},
		{Name: "blk.1.ffn_down.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{ff, embd}, WriterTo: bytes.NewReader(f32Blob(ffnData))},
		{Name: "blk.0.ffn_down_shexp.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{shexp, embd}, WriterTo: bytes.NewReader(f32Blob(sh))},
		{Name: "blk.0.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{2, 3, 4}, WriterTo: bytes.NewReader(f32Blob(ex))},
	}
	w, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	kv := fsggml.KV{
		"general.architecture":         "kimi-k31",
		"general.alignment":            uint32(32),
		"kimi-k31.block_count":         uint32(2),
		"kimi-k31.embedding_length":    uint32(embd),
		"kimi-k31.feed_forward_length": uint32(ff),
		"tokenizer.ggml.tokens":        []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
	}
	if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
		w.Close()
		t.Fatal(err)
	}
	w.Close()
	snap, err := IndexGGUF(IndexOpts{Model: "kimi-k31", Digest: "sha256-kimik31", GGUFPath: path})
	if err != nil {
		t.Fatal(err)
	}
	if snap.Fingerprint.FeedForwardLength != shexp || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
		t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
	}
	if !snap.Coverage.DenseFFNDown {
		t.Fatal("dense coverage")
	}
	if len(snap.Layers["1"].FFNDownNorms) != ff {
		t.Fatalf("norms: %d", len(snap.Layers["1"].FFNDownNorms))
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("push: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestLinkCatalogDigest(t *testing.T) {
	snap := &Snapshot{
		Digest: "sha256-a",
		Fingerprint: Fingerprint{
			Architecture:      "qwen3",
			BlockCount:        36,
			EmbeddingLength:   4096,
			FeedForwardLength: 12288,
		},
	}
	recs := []neuroncatalog.Record{
		{
			Model: "qwen3:8b", Architecture: "qwen3", BlockCount: 36,
			EmbeddingLen: 4096, FeedForward: 12288,
			Layer: 9, N: 7601, Status: neuroncatalog.StatusSwitch,
			BlobDigest: "sha256-a", Label: "pirate",
		},
		{
			Model: "qwen3:8b-q4", Architecture: "qwen3", BlockCount: 36,
			EmbeddingLen: 4096, FeedForward: 12288,
			Layer: 9, N: 7601, Status: neuroncatalog.StatusSwitch,
			BlobDigest: "sha256-b", Label: "pirate-q4",
		},
		{
			Model: "qwen3:8b", Architecture: "qwen3", BlockCount: 36,
			EmbeddingLen: 4096, FeedForward: 12288,
			Layer: 10, N: 4140, Status: neuroncatalog.StatusPublished,
			Label: "cat", // seed: no digest
		},
	}
	causal, related := LinkCatalog(snap, recs)
	if len(causal) != 1 || causal[0].Label != "pirate" {
		t.Fatalf("causal=%+v", causal)
	}
	if len(related) != 2 {
		t.Fatalf("related=%+v", related)
	}
}

func TestTwoQuantsDifferentDigests(t *testing.T) {
	t.Setenv("OLLAMA_MODELS", t.TempDir())
	dir := t.TempDir()
	p1 := filepath.Join(dir, "q4.gguf")
	p2 := filepath.Join(dir, "q8.gguf")
	writeTinyGGUF(t, p1, []uint64{8, 4}, false)
	writeTinyGGUF(t, p2, []uint64{8, 4}, false)

	s1, err := IndexGGUF(IndexOpts{Model: "m", Digest: "sha256-q4", GGUFPath: p1})
	if err != nil {
		t.Fatal(err)
	}
	s2, err := IndexGGUF(IndexOpts{Model: "m", Digest: "sha256-q8", GGUFPath: p2})
	if err != nil {
		t.Fatal(err)
	}
	path1, err := WriteFile(s1)
	if err != nil {
		t.Fatal(err)
	}
	path2, err := WriteFile(s2)
	if err != nil {
		t.Fatal(err)
	}
	if path1 == path2 {
		t.Fatalf("same path for different digests: %s", path1)
	}
	if _, err := os.Stat(path1); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path2); err != nil {
		t.Fatal(err)
	}
}

func TestIndexGGUFWidestAddressWhenScalarMissing(t *testing.T) {
	const embd, vocab = 4, 6
	ones := func(name string, n int) *fsggml.Tensor {
		raw := make([]float32, n*embd)
		for i := range raw {
			raw[i] = 1
		}
		return &fsggml.Tensor{Name: name, Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{uint64(n), embd}, WriterTo: bytes.NewReader(f32Blob(raw))}
	}
	emb := func() *fsggml.Tensor {
		return &fsggml.Tensor{Name: "token_embd.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{embd, vocab}, WriterTo: bytes.NewReader(f32Blob(make([]float32, embd*vocab)))}
	}
	index := func(t *testing.T, arch, file string, ts []*fsggml.Tensor) *Snapshot {
		t.Helper()
		dir := t.TempDir()
		path := filepath.Join(dir, file)
		w, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		kv := fsggml.KV{
			"general.architecture":  arch,
			"general.alignment":     uint32(32),
			"tokenizer.ggml.tokens": []string{"<pad>", "bowl", "owl", "owlet", "▁owl", "cat"},
		}
		kv[arch+".block_count"] = uint32(2)
		kv[arch+".embedding_length"] = uint32(embd)
		if err := fsggml.WriteGGUF(w, kv, ts); err != nil {
			w.Close()
			t.Fatal(err)
		}
		w.Close()
		snap, err := IndexGGUF(IndexOpts{Model: arch, Digest: "sha256-" + arch, GGUFPath: path})
		if err != nil {
			t.Fatal(err)
		}
		return snap
	}
	t.Run("qwen3", func(t *testing.T) {
		snap := index(t, "qwen3", "qwen3.gguf", []*fsggml.Tensor{
			emb(),
			ones("blk.0.ffn_down.weight", 8),
			ones("blk.1.ffn_down.weight", 32),
		})
		if snap.Fingerprint.FeedForwardLength != 32 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
	})
	t.Run("rwkv7", func(t *testing.T) {
		snap := index(t, "rwkv7", "rwkv7.gguf", []*fsggml.Tensor{
			emb(),
			ones("blk.0.channel_mix_value.weight", 16),
			ones("blk.1.channel_mix_value.weight", 32),
			ones("blk.0.ffn_down.weight", 999),
		})
		if snap.Fingerprint.FeedForwardLength != 32 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
	})
	t.Run("zonos3", func(t *testing.T) {
		latent := make([]float32, 99*2*2)
		snap := index(t, "zonos3", "zonos3.gguf", []*fsggml.Tensor{
			emb(),
			ones("blk.0.ffn_down.weight", 16),
			{Name: "blk.1.ffn_down_exps.weight", Kind: uint32(fsggml.TensorTypeF32), Shape: []uint64{99, 2, 2}, WriterTo: bytes.NewReader(f32Blob(latent))},
		})
		if snap.Fingerprint.FeedForwardLength != 16 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
	})
	t.Run("t5", func(t *testing.T) {
		snap := index(t, "t5", "t5.gguf", []*fsggml.Tensor{
			emb(),
			ones("dec.blk.0.ffn_down.weight", 8),
			ones("dec.blk.1.ffn_down.weight", 32),
			ones("enc.blk.0.ffn_down.weight", 9999),
			ones("blk.0.ffn_down.weight", 4),
		})
		if snap.Fingerprint.FeedForwardLength != 32 || snap.Fingerprint.FeedForwardFrom != FeedForwardFromTensor {
			t.Fatalf("ceiling: %d from %q", snap.Fingerprint.FeedForwardLength, snap.Fingerprint.FeedForwardFrom)
		}
	})
}
