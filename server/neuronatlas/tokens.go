package neuronatlas

import (
	"fmt"
	"strings"
	"unicode/utf8"

	backendggml "github.com/ollama/ollama/ml/backend/ggml"
)

const (
	RankExact  = "exact"
	RankMarked = "space_marker"
	RankPrefix = "prefix"

	// CosineAutoMaxBytes is the default ceiling for on-demand cosine without scan=1.
	CosineAutoMaxBytes int64 = 64 << 20

	// MaxTokenK caps lexical and cosine neighbor lists on the tokens route.
	MaxTokenK = 100
)

var spaceMarkers = []string{" ", "▁", "Ġ"}

// LexicalHit is one vocab string that matched the query under the atlas rank rules.
type LexicalHit struct {
	ID    int    `json:"id"`
	Token string `json:"token"`
	Rank  string `json:"rank"`
}

// LexicalGroups returns every hit in rank order: exact, then space-marker, then prefix.
// Contains-only matches are excluded.
func LexicalGroups(vocab []string, q string) (exact, marked, prefix []LexicalHit) {
	q = strings.TrimSpace(q)
	if q == "" {
		return nil, nil, nil
	}
	for id, tok := range vocab {
		if tok == q {
			exact = append(exact, LexicalHit{ID: id, Token: tok, Rank: RankExact})
			continue
		}
		if markedHit(tok, q) {
			marked = append(marked, LexicalHit{ID: id, Token: tok, Rank: RankMarked})
			continue
		}
		if prefixHit(tok, q) {
			prefix = append(prefix, LexicalHit{ID: id, Token: tok, Rank: RankPrefix})
		}
	}
	return exact, marked, prefix
}

// LexicalSearch ranks vocab hits for q and returns at most k rows.
func LexicalSearch(vocab []string, q string, k int) []LexicalHit {
	if k <= 0 {
		return nil
	}
	exact, marked, prefix := LexicalGroups(vocab, q)
	out := make([]LexicalHit, 0, k)
	for _, group := range [][]LexicalHit{exact, marked, prefix} {
		for _, h := range group {
			if len(out) >= k {
				return out
			}
			out = append(out, h)
		}
	}
	return out
}

// BestRankHits returns every hit in the best non-empty lexical rank (uncapped).
func BestRankHits(vocab []string, q string) []LexicalHit {
	exact, marked, prefix := LexicalGroups(vocab, q)
	for _, group := range [][]LexicalHit{exact, marked, prefix} {
		if len(group) > 0 {
			return group
		}
	}
	return nil
}

func markedHit(tok, q string) bool {
	for _, m := range spaceMarkers {
		if tok == m+q {
			return true
		}
	}
	return false
}

func prefixHit(tok, q string) bool {
	if strings.HasPrefix(tok, q) {
		return true
	}
	for _, m := range spaceMarkers {
		if strings.HasPrefix(tok, m+q) {
			return true
		}
	}
	return false
}

// CosineQueryPick chooses the longest token in the best non-empty rank present
// in hits. Prefer BestRankHits when the display list may be truncated.
// Ties keep the lowest token id.
func CosineQueryPick(hits []LexicalHit) (LexicalHit, bool) {
	if len(hits) == 0 {
		return LexicalHit{}, false
	}
	bestRank := hits[0].Rank
	best := hits[0]
	for _, h := range hits[1:] {
		if h.Rank != bestRank {
			continue
		}
		hn, bn := utf8.RuneCountInString(h.Token), utf8.RuneCountInString(best.Token)
		if hn > bn || (hn == bn && h.ID < best.ID) {
			best = h
		}
	}
	return best, true
}

// TokenSearchResult is the /tokens payload piece.
type TokenSearchResult struct {
	Query       string            `json:"query"`
	Lexical     []LexicalHit      `json:"lexical"`
	QueryToken  *LexicalHit       `json:"query_token,omitempty"`
	Cosine      []TokenCosineHit  `json:"cosine,omitempty"`
	CosineNote  string            `json:"cosine_note,omitempty"` // "skipped" when over size cap
}

// TokenCosineHit is a cosine neighbor with its vocab string when known.
type TokenCosineHit struct {
	ID    int     `json:"id"`
	Token string  `json:"token,omitempty"`
	Score float32 `json:"score"`
	Provenance string `json:"provenance"`
}

// SearchTokens runs lexical rank and optional cosine against the snapshot's GGUF.
func SearchTokens(snap *Snapshot, ggufPath, q string, k int, forceScan bool) (TokenSearchResult, error) {
	if snap == nil {
		return TokenSearchResult{}, fmt.Errorf("atlas: nil snapshot")
	}
	if k <= 0 {
		k = 20
	}
	if k > MaxTokenK {
		k = MaxTokenK
	}
	q = strings.TrimSpace(q)
	out := TokenSearchResult{
		Query:   q,
		Lexical: LexicalSearch(snap.Vocab, q, k),
	}
	// Cosine query comes from the full best rank, not the truncated display list.
	pick, ok := CosineQueryPick(BestRankHits(snap.Vocab, q))
	if !ok {
		return out, nil
	}
	out.QueryToken = &pick

	if snap.TokenEmbd == nil || !snap.TokenEmbd.RowIsToken {
		out.CosineNote = "skipped"
		return out, nil
	}
	if !forceScan && snap.TokenEmbd.SizeBytes > CosineAutoMaxBytes {
		out.CosineNote = "skipped"
		return out, nil
	}
	path := strings.TrimSpace(ggufPath)
	if path == "" {
		path = snap.GGUFPath
	}
	if path == "" {
		out.CosineNote = "skipped"
		return out, nil
	}

	lay, err := backendggml.InspectTokenEmbd(path, snap.Fingerprint.EmbeddingLength, len(snap.Vocab))
	if err != nil {
		return out, err
	}
	if !lay.RowIsToken {
		out.CosineNote = "skipped"
		return out, nil
	}
	query, err := backendggml.ReadTokenEmbdRow(lay, pick.ID)
	if err != nil {
		return out, err
	}
	neighbors, err := backendggml.TokenEmbdCosineTopK(lay, query, pick.ID, k)
	if err != nil {
		return out, err
	}
	out.Cosine = make([]TokenCosineHit, 0, len(neighbors))
	for _, n := range neighbors {
		h := TokenCosineHit{ID: n.ID, Score: n.Score, Provenance: "token_embd"}
		if n.ID >= 0 && n.ID < len(snap.Vocab) {
			h.Token = snap.Vocab[n.ID]
		}
		out.Cosine = append(out.Cosine, h)
	}
	return out, nil
}
