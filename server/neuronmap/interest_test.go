package neuronmap

import (
	"os"
	"path/filepath"
	"testing"
)

func TestSelectNeuronsBothEnds(t *testing.T) {
	configured := []Candidate{{Layer: 9, N: 7601}, {Layer: 10, N: 4140}, {Layer: 9, N: 7441}}
	got, err := SelectNeurons(configured, nil, -1, false)
	if err != nil || len(got) != 3 {
		t.Fatalf("%v %v", got, err)
	}
	got, err = SelectNeurons(configured, []Candidate{{Layer: 9, N: 7601}}, -1, false)
	if err != nil || len(got) != 1 || got[0].N != 7601 {
		t.Fatalf("%v %v", got, err)
	}
	if _, err := SelectNeurons(configured, []Candidate{{Layer: 5, N: 1}}, -1, false); err == nil {
		t.Fatal("explicit neuron outside the interest list")
	}
	got, err = SelectNeurons(configured, nil, 9, false)
	if err != nil || len(got) != 2 {
		t.Fatalf("layer filter: %v %v", got, err)
	}
	if _, err := SelectNeurons(configured, nil, 9, true); err == nil {
		t.Fatal("sweep plus interest list")
	}
	if got, err := SelectNeurons(nil, nil, 9, true); err != nil || got != nil {
		t.Fatalf("sweep without a list should pass through: %v %v", got, err)
	}
}

func TestLoadInterestFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "neurons.txt")
	body := "# pirate\nL9.N7601\nL10.N4140\n"
	if err := os.WriteFile(path, []byte(body), 0o644); err != nil {
		t.Fatal(err)
	}
	got, err := LoadInterest("@" + path)
	if err != nil || len(got) != 2 || got[0].N != 7601 || got[1].Layer != 10 {
		t.Fatalf("%v %v", got, err)
	}
	got, err = LoadInterest("L9.N7601 L26.N2117")
	if err != nil || len(got) != 2 {
		t.Fatalf("space list: %v %v", got, err)
	}
}
