package neuronmap

import (
	"strings"
	"unicode"
)

// DistinctNGramRate is the share of unique n-grams among consecutive word
// n-grams in text. Low rates mean collapse / repetition (Lyra-style break).
func DistinctNGramRate(text string, n int) float64 {
	if n < 1 {
		n = 4
	}
	words := wordsOf(text)
	if len(words) < n {
		if len(words) == 0 {
			return 0
		}
		return 1
	}
	seen := make(map[string]struct{}, len(words))
	total := 0
	for i := 0; i+n <= len(words); i++ {
		key := strings.Join(words[i:i+n], " ")
		seen[key] = struct{}{}
		total++
	}
	if total == 0 {
		return 0
	}
	return float64(len(seen)) / float64(total)
}

// CollapseCut is the fluency floor used when finding a layer's collapse length.
const CollapseCut = 0.61

func wordsOf(text string) []string {
	fields := strings.FieldsFunc(strings.ToLower(text), func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsNumber(r)
	})
	out := make([]string, 0, len(fields))
	for _, w := range fields {
		if w != "" {
			out = append(out, w)
		}
	}
	return out
}
