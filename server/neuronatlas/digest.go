package neuronatlas

import (
	"crypto/sha256"
	"encoding/hex"
	"strings"
)

// DigestFromModelLayers returns the atlas snapshot id for one or more
// application/vnd.ollama.image.model layer digests. A single shard keeps its
// digest. Split GGUFs hash the ordered shard digests.
func DigestFromModelLayers(digests []string) string {
	clean := make([]string, 0, len(digests))
	for _, d := range digests {
		d = strings.TrimSpace(d)
		if d == "" {
			continue
		}
		clean = append(clean, d)
	}
	if len(clean) == 0 {
		return ""
	}
	if len(clean) == 1 {
		return clean[0]
	}
	h := sha256.New()
	for _, d := range clean {
		_, _ = h.Write([]byte(d))
		_, _ = h.Write([]byte{0})
	}
	return "sha256-" + hex.EncodeToString(h.Sum(nil))
}

// SanitizeDigestFile turns a digest into a safe filename stem.
func SanitizeDigestFile(digest string) string {
	return strings.Map(func(r rune) rune {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_', r == '.':
			return r
		default:
			return '_'
		}
	}, strings.TrimSpace(digest))
}
