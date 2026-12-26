package neuronatlas

import (
	"strings"

	"github.com/ollama/ollama/server/neuroncatalog"
)

const (
	LinkCausal  = "causal"
	LinkRelated = "related"
)

// LinkedRecord is a catalog row classified against a snapshot digest.
type LinkedRecord struct {
	Link          string  `json:"link"` // causal | related
	Model         string  `json:"model"`
	ID            string  `json:"id"`
	Layer         int     `json:"layer"`
	N             int     `json:"n"`
	Sign          int     `json:"sign"`
	Label         string  `json:"label"`
	PeakRaw       float32 `json:"peak_raw"`
	WrittenLength float32 `json:"written_length,omitempty"`
	Status        string  `json:"status"`
	BlobDigest    string  `json:"blob_digest,omitempty"`
	Span          string  `json:"span,omitempty"`
}

// LinkCounts summarizes catalog attachment for the overview route.
type LinkCounts struct {
	Causal  int `json:"causal"`
	Related int `json:"related"`
}

// LinkCatalog classifies catalog rows against the snapshot.
// Causal requires an equal blob digest. Same fingerprint with a different or
// empty digest is related. Seed rows (no digest) are related when the shape matches.
func LinkCatalog(snap *Snapshot, recs []neuroncatalog.Record) (causal, related []LinkedRecord) {
	if snap == nil {
		return nil, nil
	}
	fp := snap.Fingerprint.CatalogFP()
	digest := strings.TrimSpace(snap.Digest)
	for _, r := range recs {
		if !fingerprintMatch(fp, r) {
			continue
		}
		link := LinkRelated
		rd := strings.TrimSpace(r.BlobDigest)
		if rd != "" && digest != "" && rd == digest {
			link = LinkCausal
		}
		item := LinkedRecord{
			Link:          link,
			Model:         r.Model,
			ID:            r.ID(),
			Layer:         r.Layer,
			N:             r.N,
			Sign:          r.Sign,
			Label:         r.Label,
			PeakRaw:       r.PeakRaw,
			WrittenLength: r.WrittenLength,
			Status:        r.Status,
			BlobDigest:    rd,
			Span:          r.Span,
		}
		if link == LinkCausal {
			causal = append(causal, item)
		} else {
			related = append(related, item)
		}
	}
	return causal, related
}

func fingerprintMatch(fp neuroncatalog.Fingerprint, r neuroncatalog.Record) bool {
	return r.Architecture == fp.Architecture &&
		r.BlockCount == fp.BlockCount &&
		r.EmbeddingLen == fp.EmbeddingLen &&
		r.FeedForward == fp.FeedForward
}

// CountLinks returns causal/related sizes.
func CountLinks(causal, related []LinkedRecord) LinkCounts {
	return LinkCounts{Causal: len(causal), Related: len(related)}
}
