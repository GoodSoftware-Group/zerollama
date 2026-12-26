package neuronmap

import "testing"

func TestParseNeuronList(t *testing.T) {
	got, err := ParseNeuronList("L9.N7601, 10:4140")
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 || got[0].Layer != 9 || got[0].N != 7601 || got[1].Layer != 10 || got[1].N != 4140 {
		t.Fatalf("%+v", got)
	}
}
