package sample

import "math"

// CoupledMix is the per-token noise key. The same (seed, position, token)
// on the draft and the target is what makes a seeded sample match plain
// decoding. The mix is 32-bit so it can run as int32 arithmetic on device.
func CoupledMix(seed uint32, position int, token uint32) uint32 {
	z := seed + 0x9E3779B9*uint32(position+1) + 0x85EBCA6B*(token+1)
	z ^= z >> 16
	z *= 0x7FEB352D
	z ^= z >> 15
	z *= 0x846CA68B
	z ^= z >> 16
	return z
}

// CoupledGumbel is -log(-log(u)) for u in (0, 1) taken from the top 24 bits.
func CoupledGumbel(seed uint32, position int, token uint32) float32 {
	z := CoupledMix(seed, position, token)
	u := (float32((z>>8)&0xFFFFFF) + 0.5) / 16777216.0
	return float32(-math.Log(float64(-math.Log(float64(u)))))
}
