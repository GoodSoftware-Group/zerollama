package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"time"

	"github.com/spf13/cobra"

	"github.com/ollama/ollama/envconfig"
	"github.com/ollama/ollama/llm"
)

// NewDecisionsCommand groups typed-decision helpers (compile today).
func NewDecisionsCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "decisions",
		Short: "Typed decisions helpers (compile a head for any text model)",
	}
	cmd.AddCommand(newDecisionsCompileCommand())
	return cmd
}

func newDecisionsCompileCommand() *cobra.Command {
	var (
		dataPath string
		width    int
		epochs   int
		lr       float64
		holdout  float64
		seed     int64
	)
	cmd := &cobra.Command{
		Use:   "compile MODEL",
		Short: "Train a narrow decisions head on a text model from decisions.jsonl",
		Long: `Embed each labeled decision with MODEL (--embeddings --pooling last via serve),
train a closed-set dual head, and store backend_paths.decisions_heads only when
holdout top-1 beats raw cosine.

Why closed-set CE (not LoRA / not 60M InfoNCE): /v1/decisions asks softmax over
this question's criteria; chat weights stay frozen so the same tag still chats.
Why a holdout gate: keeping a head that only beat train accuracy overfits.

Each JSONL line:
  {"state":"...","question":{"type":"choice","instructions":"...","criteria":{...}},"answer":"key"}

Requires a running zerollama serve (OLLAMA_HOST). Lab ports only from agents.
`,
		Args: cobra.ExactArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			examples, err := llm.LoadDecisionsTrainJSONL(dataPath)
			if err != nil {
				return err
			}
			body, err := json.Marshal(map[string]any{
				"model":    args[0],
				"examples": examples,
				"width":    width,
				"epochs":   epochs,
				"lr":       lr,
				"holdout":  holdout,
				"seed":     seed,
			})
			if err != nil {
				return err
			}
			ctx, cancel := context.WithTimeout(cmd.Context(), 2*time.Hour)
			defer cancel()
			return postDecisionsCompile(ctx, body, cmd.OutOrStdout())
		},
	}
	cmd.Flags().StringVar(&dataPath, "data", "", "decisions.jsonl (required)")
	cmd.Flags().IntVar(&width, "width", 128, "projection width")
	cmd.Flags().IntVar(&epochs, "epochs", 20, "training epochs")
	cmd.Flags().Float64Var(&lr, "lr", 0.01, "SGD learning rate")
	cmd.Flags().Float64Var(&holdout, "holdout", 0.1, "holdout fraction")
	cmd.Flags().Int64Var(&seed, "seed", 42, "RNG seed")
	_ = cmd.MarkFlagRequired("data")
	return cmd
}

func postDecisionsCompile(ctx context.Context, body []byte, out io.Writer) error {
	u := envconfig.ConnectableHost().JoinPath("/api/decisions/compile")
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, u.String(), bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Errorf("decisions compile: is zerollama serve running? %w", err)
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return err
	}
	if resp.StatusCode >= 400 {
		var errBody struct {
			Error string `json:"error"`
		}
		_ = json.Unmarshal(raw, &errBody)
		if errBody.Error != "" {
			return fmt.Errorf("%s", errBody.Error)
		}
		return fmt.Errorf("compile failed: %s: %s", resp.Status, string(raw))
	}
	var res llm.DecisionsCompileResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return err
	}
	enc := json.NewEncoder(out)
	enc.SetIndent("", "  ")
	if err := enc.Encode(res); err != nil {
		return err
	}
	if res.Kept {
		fmt.Fprintf(os.Stderr, "stored %s\n", res.HeadsPath)
	} else {
		fmt.Fprintf(os.Stderr, "%s\n", res.Message)
	}
	return nil
}
