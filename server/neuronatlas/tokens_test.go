package neuronatlas

import "testing"

func TestLexicalSearchRanks(t *testing.T) {
	vocab := []string{
		"<pad>",
		"bowl",
		"owl",
		"owlet",
		"▁owl",
		" giraffe",
	}
	hits := LexicalSearch(vocab, "owl", 10)
	if len(hits) < 2 {
		t.Fatalf("hits=%v", hits)
	}
	if hits[0].Token != "owl" || hits[0].Rank != RankExact {
		t.Fatalf("exact first: %+v", hits[0])
	}
	// ▁owl is space-marker rank; owlet is prefix; bowl must be absent
	for _, h := range hits {
		if h.Token == "bowl" {
			t.Fatalf("bowl must not match owl: %+v", hits)
		}
	}
	var sawMarked, sawPrefix bool
	for _, h := range hits {
		if h.Token == "▁owl" && h.Rank == RankMarked {
			sawMarked = true
		}
		if h.Token == "owlet" && h.Rank == RankPrefix {
			sawPrefix = true
		}
	}
	if !sawMarked || !sawPrefix {
		t.Fatalf("expected marked and prefix: %+v", hits)
	}

	pick, ok := CosineQueryPick(hits)
	if !ok || pick.Token != "owl" {
		t.Fatalf("cosine query pick: %+v ok=%v", pick, ok)
	}
}

func TestLexicalSearchSpaceMarkerOnly(t *testing.T) {
	vocab := []string{"▁cat", "catch", "dog"}
	hits := LexicalSearch(vocab, "cat", 5)
	if len(hits) == 0 || hits[0].Token != "▁cat" || hits[0].Rank != RankMarked {
		t.Fatalf("got %+v", hits)
	}
	pick, _ := CosineQueryPick(hits)
	if pick.Token != "▁cat" {
		t.Fatalf("pick %+v", pick)
	}
}

func TestCosineQueryPickIgnoresTruncation(t *testing.T) {
	// Many short prefix hits before a longer one; display k=2 would hide the long token.
	vocab := make([]string, 0, 30)
	for i := 0; i < 25; i++ {
		vocab = append(vocab, "ow"+string(rune('a'+i)))
	}
	vocab = append(vocab, "owllllllllong")
	display := LexicalSearch(vocab, "ow", 2)
	if len(display) != 2 {
		t.Fatalf("display=%+v", display)
	}
	pick, ok := CosineQueryPick(BestRankHits(vocab, "ow"))
	if !ok || pick.Token != "owllllllllong" {
		t.Fatalf("pick %+v from display would have been %+v", pick, display)
	}
}
