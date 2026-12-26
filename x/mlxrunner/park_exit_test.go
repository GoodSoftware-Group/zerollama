package mlxrunner

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ollama/ollama/x/internal/mlxthread"
)

func waitForFile(t *testing.T, path string) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(path); err == nil {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("file %s did not appear", path)
}

func TestFinishMLXJobWaitsForThePark(t *testing.T) {
	th, err := mlxthread.Start("park-exit", func() error { return nil })
	if err != nil {
		t.Fatal(err)
	}
	started := make(chan struct{})
	var finished atomic.Bool
	go func() {
		_ = th.Do(context.Background(), func() error {
			close(started)
			time.Sleep(200 * time.Millisecond)
			finished.Store(true)
			return nil
		})
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		t.Fatal("job did not start")
	}
	if err := finishMLXJob(th, nil); err != nil {
		t.Fatal(err)
	}
	if !finished.Load() {
		t.Fatal("stop returned while the park job was still running")
	}
}

func TestSignalAndWaitLetsTheJobFinish(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not on PATH")
	}
	dir := t.TempDir()
	marker := filepath.Join(dir, "parked")
	ready := filepath.Join(dir, "ready")
	cmd := exec.Command(python, "-c", `
import signal, sys, time
path, ready = sys.argv[1], sys.argv[2]
def stop(signum, frame):
    open(path, "w").write("ok")
    raise SystemExit(0)
signal.signal(signal.SIGTERM, stop)
open(ready, "w").write("ready")
time.sleep(30)
`, marker, ready)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(done)
	}()
	waitForFile(t, ready)
	signalAndWait(cmd.Process, done, 5*time.Second)
	body, err := os.ReadFile(marker)
	if err != nil || string(body) != "ok" {
		t.Fatalf("marker %q err %v", body, err)
	}
}

func TestSignalAndWaitKillsWhenTheJobIgnoresTERM(t *testing.T) {
	python, err := exec.LookPath("python3")
	if err != nil {
		t.Skip("python3 is not on PATH")
	}
	ready := filepath.Join(t.TempDir(), "ready")
	cmd := exec.Command(python, "-c", `
import signal, sys, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
open(sys.argv[1], "w").write("ready")
time.sleep(30)
`, ready)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() {
		_ = cmd.Wait()
		close(done)
	}()
	waitForFile(t, ready)
	start := time.Now()
	signalAndWait(cmd.Process, done, 300*time.Millisecond)
	if time.Since(start) > 5*time.Second {
		t.Fatalf("process still running after %s", time.Since(start))
	}
}
