package neuronmap

import (
	"strings"
	"testing"

	"github.com/ollama/ollama/api"
	"github.com/ollama/ollama/server/neuroncatalog"
)

func TestResolveCandidatesSplitFile(t *testing.T) {
	t.Parallel()
	shared := api.ExpertShared
	for _, arch := range []string{"minicpm", "granite", "mistral3", "dflash", "granite_swa", "granitehybrid"} {
		fp := neuroncatalog.Fingerprint{
			Architecture: arch,
			BlockCount:   8,
			EmbeddingLen: 8,
			FeedForward:  16,
		}
		got, err := resolveCandidates(MapOpts{Fingerprint: fp, FileDense: true, Candidates: []Candidate{{Layer: 1, N: 1}}})
		if err != nil {
			t.Fatal(err)
		}
		if len(got) != 1 || got[0].Expert != nil {
			t.Fatalf("%s dense: %+v", arch, got)
		}
		e := 0
		if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileDense: true, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
			t.Fatalf("%s dense expert: %v", arch, err)
		}
		if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileDense: true, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 1}}}); err == nil || !strings.Contains(err.Error(), "does not accept") {
			t.Fatalf("%s dense shared: %v", arch, err)
		}
		got, err = resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, Expert: &e, N: 1}}})
		if err != nil {
			t.Fatal(err)
		}
		if got[0].Expert == nil || *got[0].Expert != 0 {
			t.Fatalf("%s routed: %+v", arch, got)
		}
		if _, err := resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, N: 1}}}); err == nil || !strings.Contains(err.Error(), "requires --expert") {
			t.Fatalf("%s routed dense: %v", arch, err)
		}
		_, err = resolveCandidates(MapOpts{Fingerprint: fp, FileRouted: true, Candidates: []Candidate{{Layer: 1, Expert: &shared, N: 1}}})
		if arch == "mistral3" {
			if err == nil || !strings.Contains(err.Error(), "no shared expert") {
				t.Fatalf("%s shared: %v", arch, err)
			}
		} else if err != nil {
			t.Fatalf("%s shared: %v", arch, err)
		}
		dense, routed := MapFileGates(arch, 1, 0)
		if !dense || routed {
			t.Fatalf("%s dense gates dense=%v routed=%v", arch, dense, routed)
		}
		dense, routed = MapFileGates(arch, 0, 1)
		if dense || !routed {
			t.Fatalf("%s routed gates dense=%v routed=%v", arch, dense, routed)
		}
		dense, routed = MapFileGates(arch, 1, 1)
		if dense || routed {
			t.Fatalf("%s both gates dense=%v routed=%v", arch, dense, routed)
		}
		if !SplitFileRoutedOnly(arch, []string{"blk.0.ffn_down_exps.weight", "blk.0.ffn_down_shexp.weight"}) {
			t.Fatalf("%s routed-only file", arch)
		}
		if SplitFileDenseOnly(arch, []string{"blk.0.ffn_down_exps.weight"}) {
			t.Fatalf("%s routed-only is not dense", arch)
		}
		if !SplitFileDenseOnly(arch, []string{"blk.0.ffn_down.weight", "enc.blk.0.ffn_down_exps.weight"}) {
			t.Fatalf("%s dense-only file", arch)
		}
		if SplitFileRoutedOnly(arch, []string{"blk.0.ffn_down.weight", "blk.1.ffn_down_exps.weight"}) ||
			SplitFileDenseOnly(arch, []string{"blk.0.ffn_down.weight", "blk.1.ffn_down_exps.weight"}) {
			t.Fatalf("%s both downs stay on the per-layer read", arch)
		}
	}
	if SplitFileRoutedOnly("qwen3moe", []string{"blk.0.ffn_down_exps.weight"}) ||
		SplitFileDenseOnly("qwen3", []string{"blk.0.ffn_down.weight"}) {
		t.Fatal("pure MoE and dense arches are not split files")
	}
}
