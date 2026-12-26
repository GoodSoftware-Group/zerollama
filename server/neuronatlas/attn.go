package neuronatlas

// AttnProj reports whether the snapshot stores at least one attention
// projection matrix. Computed at read time from layer tensor names; not
// written into the atlas JSON. Counts separate Q/K/V/output, fused QKV
// (attn_qkv), and output aliases (attn_out, attn_o). RMSNorm tensors
// (attn_norm, attn_q_norm, …) do not count.
func AttnProj(snap *Snapshot) bool {
	if snap == nil {
		return false
	}
	for _, ls := range snap.Layers {
		for _, t := range ls.Tensors {
			_, kind, ok := parseBlockTensor(t.Name)
			if !ok {
				continue
			}
			if isAttnProjectionKind(kind) {
				return true
			}
		}
	}
	return false
}

func isAttnProjectionKind(kind string) bool {
	switch kind {
	case "attn_q", "attn_k", "attn_v", "attn_output", "attn_out", "attn_o", "attn_qkv":
		return true
	default:
		return false
	}
}
