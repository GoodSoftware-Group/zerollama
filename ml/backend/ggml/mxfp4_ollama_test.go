package ggml

import (
	"bytes"
	"testing"
)

func TestSwapOllamaMXFP4InPlaceMatchesLoaderLayout(t *testing.T) {
	t.Parallel()
	// One 17-byte block with distinct nibbles so the shuffle is visible.
	raw := make([]byte, ollamaMXFP4BlockSize)
	raw[0] = 0x42 // scale byte stays put
	for i := 1; i < 17; i++ {
		raw[i] = byte(i)
	}
	swapped := append([]byte(nil), raw...)
	SwapOllamaMXFP4InPlace(swapped)
	if swapped[0] != 0x42 {
		t.Fatalf("scale byte moved: %x", swapped[0])
	}
	if bytes.Equal(raw[1:], swapped[1:]) {
		t.Fatal("nibble payload should change")
	}
	// Idempotent only after a second independent swap of the original.
	again := append([]byte(nil), raw...)
	SwapOllamaMXFP4InPlace(again)
	if !bytes.Equal(swapped, again) {
		t.Fatal("swap should be deterministic")
	}
}

func TestConvertToF32ErrOllamaMXFP4MatchesSwappedType39(t *testing.T) {
	t.Parallel()
	// Two blocks (64 values) of patterned kind-4 bytes.
	const ne = 64
	raw := make([]byte, 2*ollamaMXFP4BlockSize)
	for i := range raw {
		raw[i] = byte(i*3 + 7)
	}
	fromKind4, err := ConvertToF32Err(raw, 4, ne)
	if err != nil {
		t.Fatalf("kind 4: %v", err)
	}
	swapped := append([]byte(nil), raw...)
	SwapOllamaMXFP4InPlace(swapped)
	from39, err := ConvertToF32Err(swapped, 39, ne)
	if err != nil {
		t.Fatalf("type 39: %v", err)
	}
	if len(fromKind4) != ne || len(from39) != ne {
		t.Fatalf("len %d / %d want %d", len(fromKind4), len(from39), ne)
	}
	for i := range fromKind4 {
		if fromKind4[i] != from39[i] {
			t.Fatalf("index %d: kind4=%v type39=%v", i, fromKind4[i], from39[i])
		}
	}
}
