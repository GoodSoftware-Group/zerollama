package neuronatlas

import "testing"

func TestAttnProj(t *testing.T) {
	snap := &Snapshot{
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.attn_q.weight"}}},
		},
	}
	if !AttnProj(snap) {
		t.Fatal("attn_q projection should set attn_proj")
	}

	for _, kind := range []string{"attn_k", "attn_v", "attn_output", "attn_out", "attn_o", "attn_qkv"} {
		s := &Snapshot{
			Layers: map[string]LayerSnapshot{
				"1": {Tensors: []TensorInfo{{Name: "blk.1." + kind + ".weight"}}},
			},
		}
		if !AttnProj(s) {
			t.Fatalf("%s should set attn_proj", kind)
		}
	}

	normOnly := &Snapshot{
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{
				{Name: "blk.0.attn_norm.weight"},
				{Name: "blk.0.attn_q_norm.weight"},
			}},
		},
	}
	if AttnProj(normOnly) {
		t.Fatal("RMSNorm tensors must not set attn_proj")
	}

	ffnOnly := &Snapshot{
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}},
		},
	}
	if AttnProj(ffnOnly) {
		t.Fatal("ffn_down only must not set attn_proj")
	}

	if AttnProj(nil) || AttnProj(&Snapshot{}) {
		t.Fatal("empty snapshot must be false")
	}
}
