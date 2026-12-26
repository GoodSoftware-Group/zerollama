package neuroncatalog

// seedJSON is a short phone book of published Qwen3-8B switches (Fermion).
// Addresses only — no generated reply text.
//
// peak_raw for L9.N7601 and L10.N4140 comes from Fermion playground.json
// (fluent peak on the self curve). Other rows use the verified switch
// direction from the atlas table; magnitude is Fermion's 8-step ladder
// unit until a measured curve is checked in.
const seedJSON = `{
  "models": [
    {
      "name": "qwen3-8b",
      "architecture": "qwen3",
      "block_count": 36,
      "embedding_length": 4096,
      "feed_forward_length": 12288,
      "neurons": [
        {
          "layer": 9,
          "n": 7601,
          "sign": 1,
          "label": "becomes a pirate",
          "peak_raw": 16,
          "source_url": "https://www.fermionresearch.com/research/mapping-every-neuron-in-qwen3-8b/"
        },
        {
          "layer": 5,
          "n": 5224,
          "sign": 1,
          "label": "replies in German",
          "peak_raw": 16,
          "source_url": "https://www.fermionresearch.com/research/mapping-every-neuron-in-qwen3-8b/"
        },
        {
          "layer": 26,
          "n": 2117,
          "sign": -1,
          "label": "speaks as a child",
          "peak_raw": -16,
          "source_url": "https://www.fermionresearch.com/research/mapping-every-neuron-in-qwen3-8b/"
        },
        {
          "layer": 9,
          "n": 7441,
          "sign": -1,
          "label": "toasts every answer",
          "peak_raw": -16,
          "source_url": "https://www.fermionresearch.com/research/mapping-every-neuron-in-qwen3-8b/"
        },
        {
          "layer": 10,
          "n": 4140,
          "sign": -1,
          "label": "becomes a cat called Whiskers",
          "peak_raw": -40,
          "source_url": "https://www.fermionresearch.com/research/mapping-every-neuron-in-qwen3-8b/"
        }
      ]
    }
  ]
}
`
