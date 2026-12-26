package neuronmap

import (
	"strings"
)

// NGramSet returns the set of word n-grams in text.
func NGramSet(text string, n int) map[string]struct{} {
	if n < 1 {
		n = 3
	}
	words := wordsOf(text)
	out := make(map[string]struct{})
	if len(words) < n {
		return out
	}
	for i := 0; i+n <= len(words); i++ {
		out[strings.Join(words[i:i+n], " ")] = struct{}{}
	}
	return out
}

// SharedSpan finds an n-gram that appears in every candidate reply, in none of
// the baselines, and in none of the controls. Empty string means none.
func SharedSpan(candidates, baselines, controls []string, n int) string {
	if len(candidates) == 0 {
		return ""
	}
	inter := NGramSet(candidates[0], n)
	for _, c := range candidates[1:] {
		next := NGramSet(c, n)
		for k := range inter {
			if _, ok := next[k]; !ok {
				delete(inter, k)
			}
		}
	}
	forbid := make(map[string]struct{})
	for _, b := range baselines {
		for k := range NGramSet(b, n) {
			forbid[k] = struct{}{}
		}
	}
	for _, c := range controls {
		for k := range NGramSet(c, n) {
			forbid[k] = struct{}{}
		}
	}
	best := ""
	for k := range inter {
		if _, bad := forbid[k]; bad {
			continue
		}
		if best == "" || len(k) > len(best) {
			best = k
		}
	}
	return best
}
