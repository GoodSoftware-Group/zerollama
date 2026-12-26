package cmd

import (
	"fmt"
	"net/http"
	"strings"
	"time"
)

// doctorCheckModelReadiness covers minefield trap 112: a live listener / PID
// is not the same as an authenticated, answering API (and a green /api/tags
// is not a loaded runner). Complements trap 53 (which process) with "is it
// actually serving". Addendum: a correct host whose owner was stopped is
// still 112, not a bad URL. Planned restart without drain is trap 175.
func doctorCheckModelReadiness() doctorCheck {
	const name = "serving trap-112 (liveness ≠ readiness)"
	base, tcpOnly := doctorProbeGoAPI()
	if base == "" {
		detail := "no Go API reachable"
		if len(tcpOnly) > 0 {
			detail = "TCP open but /api/tags not answering on " + strings.Join(tcpOnly, ", ") + " (trap 112 — process/port ≠ API ready)"
			return doctorCheck{
				Name:    name,
				Status:  "warn",
				Detail:  detail,
				FixHint: "crash-loops or a stopped owner leave a stale/missing listener (trap 112 addendum); require /api/version + /api/tags 200, not a rewritten OLLAMA_HOST",
			}
		}
		return doctorCheck{
			Name:   name,
			Status: "ok",
			Detail: detail + " — skipped",
		}
	}

	client := &http.Client{Timeout: 5 * time.Second}
	verStatus, _ := doctorGETStatus(client, strings.TrimSuffix(base, "/")+"/api/version")
	tagsStatus, _ := doctorGETStatus(client, strings.TrimSuffix(base, "/")+"/api/tags")
	if verStatus != http.StatusOK || tagsStatus != http.StatusOK {
		return doctorCheck{
			Name:    name,
			Status:  "warn",
			Detail:  fmt.Sprintf("base=%s /api/version HTTP %d /api/tags HTTP %d (trap 112)", base, verStatus, tagsStatus),
			FixHint: "do not treat PID or TCP as model readiness; wait for version+tags 200. Do not rewrite a correct OLLAMA_HOST because the owner was stopped (trap 112 addendum)",
		}
	}

	loaded, err := doctorFetchLoadedModels(base)
	n := 0
	if err == nil {
		n = len(loaded)
	}
	if n == 0 {
		return doctorCheck{
			Name:    name,
			Status:  "ok",
			Detail:  fmt.Sprintf("API ready on %s (version+tags 200); no warm runner — PID≠loaded model (trap 112). Empty /api/ps after a restart also drops the session model (trap 175)", base),
			FixHint: "drain or keep_alive before replacing serve; agents may report generic connection errors while the listener is gone",
		}
	}
	return doctorCheck{
		Name:   name,
		Status: "ok",
		Detail: fmt.Sprintf("API ready on %s with %d loaded runner(s) (trap 112 liveness/readiness split clear)", base, n),
	}
}

func doctorGETStatus(client *http.Client, url string) (int, error) {
	resp, err := client.Get(url)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	return resp.StatusCode, nil
}
