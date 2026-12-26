package ggml

// ollamaMXFP4BlockSize is the on-disk Ollama / ggml MXFP4 block (1 scale + 16 packed nibbles).
const ollamaMXFP4BlockSize = 17

// SwapOllamaMXFP4InPlace rewrites Ollama raw MXFP4 (tensor kind 4) into ggml MXFP4
// (type 39) nibble layout. Incomplete trailing bytes past a whole number of
// 17-byte blocks are left alone. Type-39 files already use this layout and must
// not call this.
func SwapOllamaMXFP4InPlace(bts []byte) {
	const BS = ollamaMXFP4BlockSize
	var tmp [16]byte
	for j := 0; j < len(bts)/BS; j++ {
		base := j * BS
		for i := 1; i < 9; i++ {
			// transform a1b2c3 ... x7y8z9 -> 71xa82yb93zc
			a, b := bts[base+i], bts[base+i+8]
			tmp[2*(i-1)] = (a & 0x0F) | (b << 4)
			tmp[2*(i-1)+1] = (a >> 4) | (b & 0xF0)
		}
		copy(bts[base+1:base+17], tmp[:])
	}
}
