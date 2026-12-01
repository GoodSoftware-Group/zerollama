package server

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"net/http"

	"github.com/gin-gonic/gin"
)

// mediaRejectLog writes the response error for POST /v1/videos and /v1/audio/generations.
// WHY: gin's access line is only the status code. A 400 after "wan host admission ok"
// otherwise has no reason in the server log.
func (s *Server) mediaRejectLog(surface string) gin.HandlerFunc {
	return func(c *gin.Context) {
		bw := &mediaRejectWriter{ResponseWriter: c.Writer, max: 512}
		c.Writer = bw
		c.Next()
		status := bw.Status()
		if status < 400 {
			return
		}
		msg := mediaRejectMessage(bw.body.Bytes())
		attrs := []any{
			"surface", surface,
			"status", status,
			"path", c.Request.URL.Path,
		}
		if msg != "" {
			attrs = append(attrs, "error", msg)
		}
		if status == http.StatusServiceUnavailable && s != nil && s.sched != nil {
			if reasons := s.sched.LoadPauseReasons(); len(reasons) > 0 {
				attrs = append(attrs, "holds", reasons, "detail", describeLoadPauses(reasons))
			}
		}
		slog.Warn("media request rejected", attrs...)
	}
}

type mediaRejectWriter struct {
	gin.ResponseWriter
	body bytes.Buffer
	max  int
}

func (w *mediaRejectWriter) Write(b []byte) (int, error) {
	if w.body.Len() < w.max {
		remain := w.max - w.body.Len()
		if len(b) > remain {
			_, _ = w.body.Write(b[:remain])
		} else {
			_, _ = w.body.Write(b)
		}
	}
	return w.ResponseWriter.Write(b)
}

func mediaRejectMessage(body []byte) string {
	body = bytes.TrimSpace(body)
	if len(body) == 0 {
		return ""
	}
	var wrap struct {
		Error json.RawMessage `json:"error"`
	}
	if err := json.Unmarshal(body, &wrap); err != nil || len(wrap.Error) == 0 {
		return clipReject(string(body))
	}
	if wrap.Error[0] == '"' {
		var s string
		if json.Unmarshal(wrap.Error, &s) == nil {
			return clipReject(s)
		}
	}
	var e struct {
		Message string `json:"message"`
		Code    string `json:"code"`
	}
	if json.Unmarshal(wrap.Error, &e) == nil && e.Message != "" {
		if e.Code != "" {
			return clipReject(e.Code + ": " + e.Message)
		}
		return clipReject(e.Message)
	}
	return clipReject(string(body))
}

func clipReject(s string) string {
	if len(s) > 300 {
		return s[:300]
	}
	return s
}
