package neuronatlas

import "testing"

func TestResidualPush(t *testing.T) {
	cases := []struct {
		name string
		fp   Fingerprint
		want bool
	}{
		{
			name: "qwen3 kv",
			fp:   Fingerprint{Architecture: "qwen3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 12288},
			want: true,
		},
		{
			name: "qwen35 kv",
			fp:   Fingerprint{Architecture: "qwen35", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 11008},
			want: true,
		},
		{
			name: "qwen3 legacy empty from with length",
			fp:   Fingerprint{Architecture: "qwen3", FeedForwardLength: 12288},
			want: true,
		},
		{
			name: "qwen3 empty from without length",
			fp:   Fingerprint{Architecture: "qwen3"},
			want: false,
		},
		{
			name: "qwen3 tensor ff",
			fp:   Fingerprint{Architecture: "qwen3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 12288},
			want: false,
		},
		{
			name: "qwen35 tensor ff",
			fp:   Fingerprint{Architecture: "qwen35", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 11008},
			want: false,
		},
		{
			name: "qwen3moe",
			fp:   Fingerprint{Architecture: "qwen3moe", FeedForwardFrom: FeedForwardFromKV},
			want: false, // residual_push stays false; expert_push is separate
		},
		{
			name: "llama fingerprint alone",
			fp: Fingerprint{
				Architecture:      "llama",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: false,
		},
		{
			name: "qwen2 kv",
			fp: Fingerprint{
				Architecture:      "qwen2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 18944,
			},
			want: true,
		},
		{
			name: "qwen2moe",
			fp:   Fingerprint{Architecture: "qwen2moe", FeedForwardFrom: FeedForwardFromKV},
			want: false,
		},
		{
			name: "qwen2vl",
			fp:   Fingerprint{Architecture: "qwen2vl", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 18944},
			want: true,
		},
		{
			name: "gemma2 kv",
			fp: Fingerprint{
				Architecture:      "gemma2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 14336,
			},
			want: true,
		},
		{
			name: "gemma3 kv",
			fp: Fingerprint{
				Architecture:      "gemma3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 6912,
			},
			want: true,
		},
		{
			name: "gemma3n",
			fp: Fingerprint{
				Architecture:      "gemma3n",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "gemma4-assistant",
			fp: Fingerprint{
				Architecture:      "gemma4-assistant",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 4096,
			},
			want: true,
		},
		{
			name: "gemma4",
			fp: Fingerprint{
				Architecture:      "gemma4",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "deepseek2 fingerprint-only",
			fp: Fingerprint{
				Architecture:      "deepseek2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false, // residual_push needs DenseFFNDown coverage on the snapshot
		},
		{
			name: "glm4moelite fingerprint-only",
			fp: Fingerprint{
				Architecture:      "glm4moelite",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "deepseekocr fingerprint-only",
			fp: Fingerprint{
				Architecture:      "deepseekocr",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "deepseek2-ocr fingerprint-only",
			fp: Fingerprint{
				Architecture:      "deepseek2-ocr",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "glmocr",
			fp: Fingerprint{
				Architecture:      "glmocr",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 4608,
			},
			want: true,
		},
		{
			name: "olmo3",
			fp: Fingerprint{
				Architecture:      "olmo3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: true,
		},
		{
			name: "mistral3",
			fp: Fingerprint{
				Architecture:      "mistral3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 14336,
			},
			want: true,
		},
		{
			name: "mllama",
			fp: Fingerprint{
				Architecture:      "mllama",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 14336,
			},
			want: true,
		},
		{
			name: "lfm2",
			fp: Fingerprint{
				Architecture:      "lfm2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "lfm2moe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "lfm2moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "glm4moe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "glm4moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "exaone-moe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "exaone-moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "olmoe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "olmoe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 1024,
			},
			want: false,
		},
		{
			name: "phimoe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "phimoe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 1024,
			},
			want: false,
		},
		{
			name: "seed_oss",
			fp: Fingerprint{
				Architecture:      "seed_oss",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "plamo",
			fp: Fingerprint{
				Architecture:      "plamo",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "ernie4_5-moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "ernie4_5-moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "flint tensor ceiling",
			fp: Fingerprint{
				Architecture:      "flint",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "dots1 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dots1",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "deepseek tensor ceiling",
			fp: Fingerprint{
				Architecture:      "deepseek",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "arctic tensor ceiling",
			fp: Fingerprint{
				Architecture:      "arctic",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "jamba tensor ceiling",
			fp: Fingerprint{
				Architecture:      "jamba",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "bailingmoe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "bailingmoe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "bailingmoe",
			fp:   Fingerprint{Architecture: "bailingmoe", FeedForwardFrom: FeedForwardFromKV},
			want: false,
		},
		{
			name: "clover_moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "clover_moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "minimax-01 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "minimax-01",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "afmoe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "afmoe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "beam tensor ceiling",
			fp: Fingerprint{
				Architecture:      "beam",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "grok tensor ceiling",
			fp: Fingerprint{
				Architecture:      "grok",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "mellum tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mellum",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "grovemoe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "grovemoe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "inkling2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "inkling2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "llada-moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "llada-moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "rnd1 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "rnd1",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "zaya1 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "zaya1",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "minimax-m2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "minimax-m2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "smallthinker tensor ceiling",
			fp: Fingerprint{
				Architecture:      "smallthinker",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "maple tensor ceiling",
			fp: Fingerprint{
				Architecture:      "maple",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "dbrx tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dbrx",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "hunyuan-moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hunyuan-moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "hunyuan-moe",
			fp:   Fingerprint{Architecture: "hunyuan-moe", FeedForwardFrom: FeedForwardFromKV},
			want: false,
		},
		{
			name: "deci tensor ceiling",
			fp: Fingerprint{
				Architecture:      "deci",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "deci",
			fp: Fingerprint{
				Architecture:      "deci",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "plamo3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "plamo3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "plamo3",
			fp: Fingerprint{
				Architecture:      "plamo3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "plamo2",
			fp: Fingerprint{
				Architecture:      "plamo2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "apertus",
			fp: Fingerprint{
				Architecture:      "apertus",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "apertus tensor ceiling",
			fp: Fingerprint{
				Architecture:      "apertus",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "lfm3",
			fp: Fingerprint{
				Architecture:      "lfm3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "lfm3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "lfm3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "ricursive",
			fp: Fingerprint{
				Architecture:      "ricursive",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "ricursive tensor ceiling",
			fp: Fingerprint{
				Architecture:      "ricursive",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "nanbeige",
			fp: Fingerprint{
				Architecture:      "nanbeige",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "nanbeige tensor ceiling",
			fp: Fingerprint{
				Architecture:      "nanbeige",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "hunyuan-dense",
			fp: Fingerprint{
				Architecture:      "hunyuan-dense",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "hunyuan-dense tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hunyuan-dense",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "hunyuan_vl",
			fp: Fingerprint{
				Architecture:      "hunyuan_vl",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "hunyuan_vl tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hunyuan_vl",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "hrm_text",
			fp: Fingerprint{
				Architecture:      "hrm_text",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "hrm_text tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hrm_text",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "maion-coder",
			fp: Fingerprint{
				Architecture:      "maion-coder",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "maion-coder tensor ceiling",
			fp: Fingerprint{
				Architecture:      "maion-coder",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "rwkv7",
			fp: Fingerprint{
				Architecture:      "rwkv7",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "rwkv7 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "rwkv7",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "mamba",
			fp: Fingerprint{
				Architecture:      "mamba",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "mamba tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mamba",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "mamba2",
			fp: Fingerprint{
				Architecture:      "mamba2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "mamba2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mamba2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "dream",
			fp: Fingerprint{
				Architecture:      "dream",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "dream tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dream",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "llada",
			fp: Fingerprint{
				Architecture:      "llada",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "llada tensor ceiling",
			fp: Fingerprint{
				Architecture:      "llada",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "chameleon",
			fp: Fingerprint{
				Architecture:      "chameleon",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "chameleon tensor ceiling",
			fp: Fingerprint{
				Architecture:      "chameleon",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "cogvlm",
			fp: Fingerprint{
				Architecture:      "cogvlm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "cogvlm tensor ceiling",
			fp: Fingerprint{
				Architecture:      "cogvlm",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "paddleocr",
			fp: Fingerprint{
				Architecture:      "paddleocr",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "paddleocr tensor ceiling",
			fp: Fingerprint{
				Architecture:      "paddleocr",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "t5",
			fp: Fingerprint{
				Architecture:      "t5",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "t5 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "t5",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "t5encoder",
			fp: Fingerprint{
				Architecture:      "t5encoder",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "t5encoder tensor ceiling",
			fp: Fingerprint{
				Architecture:      "t5encoder",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "bert",
			fp: Fingerprint{
				Architecture:      "bert",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "bert tensor ceiling",
			fp: Fingerprint{
				Architecture:      "bert",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "nomic-bert",
			fp: Fingerprint{
				Architecture:      "nomic-bert",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "nomic-bert tensor ceiling",
			fp: Fingerprint{
				Architecture:      "nomic-bert",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "jina-bert-v2",
			fp: Fingerprint{
				Architecture:      "jina-bert-v2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "jina-bert-v2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "jina-bert-v2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "jina-bert-v3",
			fp: Fingerprint{
				Architecture:      "jina-bert-v3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "jina-bert-v3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "jina-bert-v3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "nomic-bert-moe",
			fp: Fingerprint{
				Architecture:      "nomic-bert-moe",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "nomic-bert-moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "nomic-bert-moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "modern-bert",
			fp: Fingerprint{
				Architecture:      "modern-bert",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "modern-bert tensor ceiling",
			fp: Fingerprint{
				Architecture:      "modern-bert",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "neo-bert",
			fp: Fingerprint{
				Architecture:      "neo-bert",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "neo-bert tensor ceiling",
			fp: Fingerprint{
				Architecture:      "neo-bert",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "eurobert",
			fp: Fingerprint{
				Architecture:      "eurobert",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "eurobert tensor ceiling",
			fp: Fingerprint{
				Architecture:      "eurobert",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "gemma-embedding",
			fp: Fingerprint{
				Architecture:      "gemma-embedding",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "gemma-embedding tensor ceiling",
			fp: Fingerprint{
				Architecture:      "gemma-embedding",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "gemma-embedding2",
			fp: Fingerprint{
				Architecture:      "gemma-embedding2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "gemma-embedding2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "gemma-embedding2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "pangu-embedded",
			fp: Fingerprint{
				Architecture:      "pangu-embedded",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "pangu-embedded tensor ceiling",
			fp: Fingerprint{
				Architecture:      "pangu-embedded",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "llama-embed",
			fp: Fingerprint{
				Architecture:      "llama-embed",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "kokoro",
			fp: Fingerprint{
				Architecture:      "kokoro",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "kokoro tensor ceiling",
			fp: Fingerprint{
				Architecture:      "kokoro",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "pockettts",
			fp: Fingerprint{
				Architecture:      "pockettts",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "pockettts tensor ceiling",
			fp: Fingerprint{
				Architecture:      "pockettts",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "tiny-voca",
			fp: Fingerprint{
				Architecture:      "tiny-voca",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "tiny-voca tensor ceiling",
			fp: Fingerprint{
				Architecture:      "tiny-voca",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "qwen3tts",
			fp: Fingerprint{
				Architecture:      "qwen3tts",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "qwen3tts tensor ceiling",
			fp: Fingerprint{
				Architecture:      "qwen3tts",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "eagle3",
			fp: Fingerprint{
				Architecture:      "eagle3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "eagle3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "eagle3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "dflash",
			fp: Fingerprint{
				Architecture:      "dflash",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "dflash tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dflash",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "dflash-draft",
			fp: Fingerprint{
				Architecture:      "dflash-draft",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "dflash-draft tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dflash-draft",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "clef",
			fp: Fingerprint{
				Architecture:      "clef",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "clef tensor ceiling",
			fp: Fingerprint{
				Architecture:      "clef",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "vllm-decision2",
			fp: Fingerprint{
				Architecture:      "vllm-decision2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "vllm-decision2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "vllm-decision2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "laya",
			fp: Fingerprint{
				Architecture:      "laya",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "laya tensor ceiling",
			fp: Fingerprint{
				Architecture:      "laya",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "rwkv6",
			fp: Fingerprint{
				Architecture:      "rwkv6",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "rwkv6 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "rwkv6",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "kimi-k3",
			fp: Fingerprint{
				Architecture:      "kimi-k3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "kimi-k3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "kimi-k3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "kimi-k31",
			fp: Fingerprint{
				Architecture:      "kimi-k31",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "kimi-k31 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "kimi-k31",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "graniteswitch",
			fp: Fingerprint{
				Architecture:      "graniteswitch",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "graniteswitch tensor ceiling",
			fp: Fingerprint{
				Architecture:      "graniteswitch",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "falcon-h1",
			fp: Fingerprint{
				Architecture:      "falcon-h1",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 2048,
			},
			want: true,
		},
		{
			name: "falcon-h1 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "falcon-h1",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "bitnet",
			fp: Fingerprint{
				Architecture:      "bitnet",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "granite",
			fp: Fingerprint{
				Architecture:      "granite",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 4096,
			},
			want: true,
		},
		{
			name: "granite tensor ceiling",
			fp: Fingerprint{
				Architecture:      "granite",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 4096,
			},
			want: false,
		},
		{
			name: "granite_swa tensor ceiling",
			fp: Fingerprint{
				Architecture:      "granite_swa",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "granitehybrid tensor ceiling",
			fp: Fingerprint{
				Architecture:      "granitehybrid",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 5120,
			},
			want: false,
		},
		{
			name: "bailingmoe2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "bailingmoe2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2816,
			},
			want: false,
		},
		{
			name: "bailingmoe3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "bailingmoe3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "cohere2moe tensor ceiling",
			fp: Fingerprint{
				Architecture:      "cohere2moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "glm5-next tensor ceiling",
			fp: Fingerprint{
				Architecture:      "glm5-next",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "glm-dsa tensor ceiling",
			fp: Fingerprint{
				Architecture:      "glm-dsa",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "xing4_0 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "xing4_0",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "laguna tensor ceiling",
			fp: Fingerprint{
				Architecture:      "laguna",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "k2-horizon tensor ceiling",
			fp: Fingerprint{
				Architecture:      "k2-horizon",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "kimi-linear tensor ceiling",
			fp: Fingerprint{
				Architecture:      "kimi-linear",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "dots3note tensor ceiling",
			fp: Fingerprint{
				Architecture:      "dots3note",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "minimax-m3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "minimax-m3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "mistral-large4 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mistral-large4",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "mistral4 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mistral4",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "step35 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "step35",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "hy_v3 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hy_v3",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "hy_v4 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "hy_v4",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "deepseek32 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "deepseek32",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "deepseek4 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "deepseek4",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "deepseek41 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "deepseek41",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "qwen4exp tensor ceiling",
			fp: Fingerprint{
				Architecture:      "qwen4exp",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "kolibri1 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "kolibri1",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "mimo2 tensor ceiling",
			fp: Fingerprint{
				Architecture:      "mimo2",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 3072,
			},
			want: false,
		},
		{
			name: "minicpm",
			fp: Fingerprint{
				Architecture:      "minicpm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 4096,
			},
			want: true,
		},
		{
			name: "talkie",
			fp: Fingerprint{
				Architecture:      "talkie",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "limite",
			fp: Fingerprint{
				Architecture:      "limite",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "muse-glimmer",
			fp: Fingerprint{
				Architecture:      "muse-glimmer",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "minicpm3",
			fp: Fingerprint{
				Architecture:      "minicpm3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "arwkv7",
			fp: Fingerprint{
				Architecture:      "arwkv7",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "rwkv6qwen2",
			fp: Fingerprint{
				Architecture:      "rwkv6qwen2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "sensenova_u1",
			fp: Fingerprint{
				Architecture:      "sensenova_u1",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "ernie4_5",
			fp: Fingerprint{
				Architecture:      "ernie4_5",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "plm",
			fp: Fingerprint{
				Architecture:      "plm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "spark2_5",
			fp: Fingerprint{
				Architecture:      "spark2_5",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "maincoder",
			fp: Fingerprint{
				Architecture:      "maincoder",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "gpt2",
			fp: Fingerprint{
				Architecture:      "gpt2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "gptneox",
			fp: Fingerprint{
				Architecture:      "gptneox",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "arcee",
			fp: Fingerprint{
				Architecture:      "arcee",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "openelm",
			fp: Fingerprint{
				Architecture:      "openelm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "openelm tensor ceiling",
			fp: Fingerprint{
				Architecture:      "openelm",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "refact",
			fp: Fingerprint{
				Architecture:      "refact",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "mpt",
			fp: Fingerprint{
				Architecture:      "mpt",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "starcoder",
			fp: Fingerprint{
				Architecture:      "starcoder",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "jais2",
			fp: Fingerprint{
				Architecture:      "jais2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "jais",
			fp: Fingerprint{
				Architecture:      "jais",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "codeshell",
			fp: Fingerprint{
				Architecture:      "codeshell",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "bloom",
			fp: Fingerprint{
				Architecture:      "bloom",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "chatglm",
			fp: Fingerprint{
				Architecture:      "chatglm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "orion",
			fp: Fingerprint{
				Architecture:      "orion",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "xverse",
			fp: Fingerprint{
				Architecture:      "xverse",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "exaone4",
			fp: Fingerprint{
				Architecture:      "exaone4",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "starcoder2",
			fp: Fingerprint{
				Architecture:      "starcoder2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "baichuan",
			fp: Fingerprint{
				Architecture:      "baichuan",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "falcon",
			fp: Fingerprint{
				Architecture:      "falcon",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "cohere2",
			fp: Fingerprint{
				Architecture:      "cohere2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "stablelm",
			fp: Fingerprint{
				Architecture:      "stablelm",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "exaone",
			fp: Fingerprint{
				Architecture:      "exaone",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "olmo",
			fp: Fingerprint{
				Architecture:      "olmo",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: true,
		},
		{
			name: "internlm2",
			fp: Fingerprint{
				Architecture:      "internlm2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "phi2",
			fp: Fingerprint{
				Architecture:      "phi2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 10240,
			},
			want: true,
		},
		{
			name: "nemotron",
			fp: Fingerprint{
				Architecture:      "nemotron",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "smollm3",
			fp: Fingerprint{
				Architecture:      "smollm3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "qwen",
			fp: Fingerprint{
				Architecture:      "qwen",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: true,
		},
		{
			name: "command-r",
			fp: Fingerprint{
				Architecture:      "command-r",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "phi3",
			fp: Fingerprint{
				Architecture:      "phi3",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "olmo2",
			fp: Fingerprint{
				Architecture:      "olmo2",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: true,
		},
		{
			name: "glm4",
			fp: Fingerprint{
				Architecture:      "glm4",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 11008,
			},
			want: true,
		},
		{
			name: "nemotron_h",
			fp: Fingerprint{
				Architecture:      "nemotron_h",
				FeedForwardFrom:   FeedForwardFromKV,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "nemotron_h tensor ceiling",
			fp: Fingerprint{
				Architecture:      "nemotron_h",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 8192,
			},
			want: true,
		},
		{
			name: "nemotron_h_moe fingerprint-only",
			fp: Fingerprint{
				Architecture:      "nemotron_h_moe",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 2048,
			},
			want: false,
		},
		{
			name: "llama4 fingerprint-only",
			fp: Fingerprint{
				Architecture:      "llama4",
				FeedForwardFrom:   FeedForwardFromTensor,
				FeedForwardLength: 8192,
			},
			want: false, // residual_push needs DenseFFNDown coverage on the snapshot
		},
		{
			name: "empty arch",
			fp:   Fingerprint{FeedForwardFrom: FeedForwardFromKV},
			want: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := ResidualPush(tc.fp); got != tc.want {
				t.Fatalf("ResidualPush(%+v)=%v want %v", tc.fp, got, tc.want)
			}
			info := SteerForFingerprint(tc.fp)
			if info.ResidualPush != tc.want {
				t.Fatalf("SteerInfo.ResidualPush=%v", info.ResidualPush)
			}
			if info.Architecture != tc.fp.Architecture {
				t.Fatalf("architecture %q", info.Architecture)
			}
			wantExpert := tc.fp.Architecture == "qwen2moe" || tc.fp.Architecture == "qwen3moe" ||
				tc.fp.Architecture == "qwen3vlmoe" ||
				tc.fp.Architecture == "qwen35moe" || tc.fp.Architecture == "qwen3next" ||
				tc.fp.Architecture == "gptoss" || tc.fp.Architecture == "gpt-oss" ||
				tc.fp.Architecture == "gemma4" || tc.fp.Architecture == "deepseek" || tc.fp.Architecture == "dots1" || tc.fp.Architecture == "flint" || tc.fp.Architecture == "ernie4_5-moe" || tc.fp.Architecture == "afmoe" || tc.fp.Architecture == "deepseek2" ||
				tc.fp.Architecture == "llama4" || tc.fp.Architecture == "glm4moelite" ||
				tc.fp.Architecture == "deepseekocr" || tc.fp.Architecture == "deepseek2-ocr" || tc.fp.Architecture == "lfm2moe" || tc.fp.Architecture == "jamba" || tc.fp.Architecture == "arctic" || tc.fp.Architecture == "beam" || tc.fp.Architecture == "mimo2" || tc.fp.Architecture == "grok" || tc.fp.Architecture == "nomic-bert-moe" ||
				tc.fp.Architecture == "nemotron_h_moe" || tc.fp.Architecture == "glm4moe" ||
				tc.fp.Architecture == "exaone-moe" ||
				tc.fp.Architecture == "olmoe" || tc.fp.Architecture == "phimoe" || tc.fp.Architecture == "dbrx" || tc.fp.Architecture == "maple" || tc.fp.Architecture == "smallthinker" || tc.fp.Architecture == "minimax-m2" || tc.fp.Architecture == "minimax-01" || tc.fp.Architecture == "mellum" || tc.fp.Architecture == "grovemoe" || tc.fp.Architecture == "inkling2" || tc.fp.Architecture == "zaya1" || tc.fp.Architecture == "llada-moe" || tc.fp.Architecture == "rnd1" ||
				tc.fp.Architecture == "hunyuan-moe" || tc.fp.Architecture == "clover_moe" || tc.fp.Architecture == "granitemoe" || tc.fp.Architecture == "granite_swa" || tc.fp.Architecture == "granitehybrid" || tc.fp.Architecture == "bailingmoe2" || tc.fp.Architecture == "bailingmoe3" || tc.fp.Architecture == "cohere2moe" || tc.fp.Architecture == "glm5-next" || tc.fp.Architecture == "laguna" || tc.fp.Architecture == "k2-horizon" || tc.fp.Architecture == "kimi-linear" || tc.fp.Architecture == "dots3note" || tc.fp.Architecture == "minimax-m3" || tc.fp.Architecture == "mistral-large4" || tc.fp.Architecture == "mistral4" || tc.fp.Architecture == "step35" || tc.fp.Architecture == "hy_v3" || tc.fp.Architecture == "hy_v4" || tc.fp.Architecture == "deepseek32" || tc.fp.Architecture == "deepseek4" || tc.fp.Architecture == "deepseek41" || tc.fp.Architecture == "qwen4exp" || tc.fp.Architecture == "kolibri1" || tc.fp.Architecture == "glm-dsa" || tc.fp.Architecture == "xing4_0" || tc.fp.Architecture == "bailingmoe" || tc.fp.Architecture == "mistral3" || tc.fp.Architecture == "minicpm" || tc.fp.Architecture == "granite" || tc.fp.Architecture == "dflash"
			if info.ExpertPush != wantExpert {
				t.Fatalf("ExpertPush=%v want %v", info.ExpertPush, wantExpert)
			}
		})
	}
}

func TestMimo2Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "mimo2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "mimo2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("mimo2 without dense coverage must stay residual_push false")
	}
}

func TestKolibri1Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kolibri1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestQwen4ExpSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "qwen4exp", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestDeepseek41Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek41", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestDeepseek4Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestFalconH1Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "falcon-h1", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "falcon-h1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestGraniteswitchSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "graniteswitch", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "graniteswitch", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestNanbeigeSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "nanbeige", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "nanbeige", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestHunyuanDenseSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "hunyuan-dense", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "hunyuan-dense", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestHunyuanVlSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "hunyuan_vl", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "hunyuan_vl", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestHrmTextSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "hrm_text", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "hrm_text", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestMaionCoderSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "maion-coder", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "maion-coder", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestDreamSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "dream", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "dream", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestBertFamilySnapshot(t *testing.T) {
	for _, arch := range []string{"bert", "nomic-bert", "jina-bert-v2", "jina-bert-v3"} {
		kv := &Snapshot{Fingerprint: Fingerprint{Architecture: arch, FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
		if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
			t.Fatalf("%s kv: residual %v expert %v", arch, ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
		}
		tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: arch, FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
		if ResidualPushSnapshot(tensor) {
			t.Fatalf("%s tensor ceiling must stay residual_push false", arch)
		}
	}
}

func TestNomicBertMoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "nomic-bert-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "nomic-bert-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("nomic-bert-moe without dense coverage must stay residual_push false")
	}
}

func TestModernBertSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "modern-bert", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "modern-bert", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(tensor) || ExpertPushSnapshot(tensor) {
		t.Fatalf("tensor: residual %v expert %v", ResidualPushSnapshot(tensor), ExpertPushSnapshot(tensor))
	}
}

func TestNeoBertSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "neo-bert", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "neo-bert", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestEurobertSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "eurobert", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "eurobert", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestGemmaEmbeddingSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "gemma-embedding", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "gemma-embedding", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestGemmaEmbedding2Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "gemma-embedding2", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "gemma-embedding2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestPanguEmbeddedSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "pangu-embedded", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "pangu-embedded", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestLlamaEmbedSnapshot(t *testing.T) {
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama-embed", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}},
		},
	}
	if !ResidualPushSnapshot(dense) || ExpertPushSnapshot(dense) {
		t.Fatalf("dense: residual %v expert %v", ResidualPushSnapshot(dense), ExpertPushSnapshot(dense))
	}
	exps := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama-embed", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(exps) || !ExpertPushSnapshot(exps) {
		t.Fatalf("expert: residual %v expert %v", ResidualPushSnapshot(exps), ExpertPushSnapshot(exps))
	}
	if ResidualPush(Fingerprint{Architecture: "llama-embed", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}) {
		t.Fatal("fingerprint residual_push must stay false")
	}
}

func TestKokoroSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "kokoro", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "kokoro", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestPocketttsSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "pockettts", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "pockettts", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestTinyVocaSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "tiny-voca", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "tiny-voca", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestQwen3TTSSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "qwen3tts", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "qwen3tts", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestEagle3Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "eagle3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "eagle3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestDflashSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "dflash", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	if !ExpertPush(kv.Fingerprint) {
		t.Fatal("fingerprint expert_push")
	}
	routed := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "dflash", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(routed) || !ExpertPushSnapshot(routed) {
		t.Fatalf("dsv4: residual %v expert %v", ResidualPushSnapshot(routed), ExpertPushSnapshot(routed))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "dflash", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestDflashDraftSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "dflash-draft", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "dflash-draft", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestClefSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "clef", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "clef", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestMistral3Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "mistral3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 14336}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	if !ResidualPush(kv.Fingerprint) || !ExpertPush(kv.Fingerprint) {
		t.Fatalf("fingerprint: residual %v expert %v", ResidualPush(kv.Fingerprint), ExpertPush(kv.Fingerprint))
	}
	routed := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "mistral3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(routed) || !ExpertPushSnapshot(routed) {
		t.Fatalf("routed: residual %v expert %v", ResidualPushSnapshot(routed), ExpertPushSnapshot(routed))
	}
}

func TestLayaSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "laya", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "laya", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestT5EncoderSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "t5encoder", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "t5encoder", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestT5Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "t5", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "t5", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestPaddleocrSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "paddleocr", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "paddleocr", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestCogvlmSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "cogvlm", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "cogvlm", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestChameleonSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "chameleon", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "chameleon", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestLladaSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "llada", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "llada", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestMambaSnapshot(t *testing.T) {
	for _, arch := range []string{"mamba", "mamba2"} {
		kv := &Snapshot{Fingerprint: Fingerprint{Architecture: arch, FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
		if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
			t.Fatalf("%s kv: residual %v expert %v", arch, ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
		}
		tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: arch, FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
		if ResidualPushSnapshot(tensor) {
			t.Fatalf("%s tensor ceiling must stay residual_push false", arch)
		}
	}
}

func TestRWKV7Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "rwkv7", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "rwkv7", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestKimiK31Snapshot(t *testing.T) {
	if ResidualPush(Fingerprint{Architecture: "kimi-k31", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}) || ExpertPush(Fingerprint{Architecture: "kimi-k31"}) {
		t.Fatal("fingerprint flags stay false until the weight index is known")
	}
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k31", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
	}
	if !ResidualPushSnapshot(dense) || ExpertPushSnapshot(dense) {
		t.Fatalf("dense: residual %v expert %v", ResidualPushSnapshot(dense), ExpertPushSnapshot(dense))
	}
	shared := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k31", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(shared) || !ExpertPushSnapshot(shared) {
		t.Fatalf("shared: residual %v expert %v", ResidualPushSnapshot(shared), ExpertPushSnapshot(shared))
	}
	latent := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k31", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(latent) || ExpertPushSnapshot(latent) {
		t.Fatalf("latent: residual %v expert %v", ResidualPushSnapshot(latent), ExpertPushSnapshot(latent))
	}
}

func TestKimiK3Snapshot(t *testing.T) {
	if ResidualPush(Fingerprint{Architecture: "kimi-k3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}) || ExpertPush(Fingerprint{Architecture: "kimi-k3"}) {
		t.Fatal("fingerprint flags stay false until the weight index is known")
	}
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
	}
	if !ResidualPushSnapshot(dense) || ExpertPushSnapshot(dense) {
		t.Fatalf("dense: residual %v expert %v", ResidualPushSnapshot(dense), ExpertPushSnapshot(dense))
	}
	shared := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(shared) || !ExpertPushSnapshot(shared) {
		t.Fatalf("shared: residual %v expert %v", ResidualPushSnapshot(shared), ExpertPushSnapshot(shared))
	}
	latent := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-k3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(latent) || ExpertPushSnapshot(latent) {
		t.Fatalf("latent: residual %v expert %v", ResidualPushSnapshot(latent), ExpertPushSnapshot(latent))
	}
}

func TestRWKV6Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "rwkv6", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "rwkv6", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestRicursiveSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "ricursive", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "ricursive", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestLfm3Snapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "lfm3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "lfm3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestApertusSnapshot(t *testing.T) {
	kv := &Snapshot{Fingerprint: Fingerprint{Architecture: "apertus", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 2048}}
	if !ResidualPushSnapshot(kv) || ExpertPushSnapshot(kv) {
		t.Fatalf("kv: residual %v expert %v", ResidualPushSnapshot(kv), ExpertPushSnapshot(kv))
	}
	tensor := &Snapshot{Fingerprint: Fingerprint{Architecture: "apertus", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(tensor) {
		t.Fatal("tensor ceiling must stay residual_push false")
	}
}

func TestXing40Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "xing4_0", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "xing4_0", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("xing4_0 without dense coverage must stay residual_push false")
	}
}

func TestGlmDsaSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "glm-dsa", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "glm-dsa", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("glm-dsa without dense coverage must stay residual_push false")
	}
}

func TestGlm5NextSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "glm5-next", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "glm5-next", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("glm5-next without dense coverage must stay residual_push false")
	}
}

func TestCohere2MoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "cohere2moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "cohere2moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("cohere2moe without dense coverage must stay residual_push false")
	}
}

func TestBailingmoe3Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "bailingmoe3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "bailingmoe3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("bailingmoe3 without dense coverage must stay residual_push false")
	}
}

func TestDeepseek32Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek32", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "deepseek32", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("deepseek32 without dense coverage must stay residual_push false")
	}
}

func TestHyV4Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "hy_v4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "hy_v4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("hy_v4 without dense coverage must stay residual_push false")
	}
}

func TestHyV3Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "hy_v3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "hy_v3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("hy_v3 without dense coverage must stay residual_push false")
	}
}

func TestStep35Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "step35", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "step35", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("step35 without dense coverage must stay residual_push false")
	}
}

func TestDeepseek2OCRSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek2-ocr", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "deepseek2-ocr", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("deepseek2-ocr without dense coverage must stay residual_push false")
	}
}

func TestMistral4Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "mistral4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "mistral4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("mistral4 without dense coverage must stay residual_push false")
	}
}

func TestMistralLarge4Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "mistral-large4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "mistral-large4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("mistral-large4 without dense coverage must stay residual_push false")
	}
}

func TestMinimaxM3Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "minimax-m3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "minimax-m3", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("minimax-m3 without dense coverage must stay residual_push false")
	}
}

func TestDots3NoteSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "dots3note", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "dots3note", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("dots3note without dense coverage must stay residual_push false")
	}
}

func TestKimiLinearSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "kimi-linear", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "kimi-linear", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("kimi-linear without dense coverage must stay residual_push false")
	}
}

func TestK2HorizonSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "k2-horizon", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "k2-horizon", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("k2-horizon without dense coverage must stay residual_push false")
	}
}

func TestLagunaSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "laguna", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "laguna", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("laguna without dense coverage must stay residual_push false")
	}
}

func TestBailingmoe2Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "bailingmoe2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "bailingmoe2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("bailingmoe2 without dense coverage must stay residual_push false")
	}
}

func TestGraniteHybridSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granitehybrid", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 5120},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "granitehybrid", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 5120}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("granitehybrid without dense coverage must stay residual_push false")
	}
}

func TestGraniteSwaSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granite_swa", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "granite_swa", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("granite_swa without dense coverage must stay residual_push false")
	}
}

func TestGraniteDenseSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granite", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 4096},
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestMinicpmDenseSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "minicpm", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 4096},
	}
	if !ResidualPushSnapshot(snap) || ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestGraniteMoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granitemoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granitemoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Coverage:    Coverage{DenseFFNDown: true},
	}
	if !ResidualPushSnapshot(dense) || ExpertPushSnapshot(dense) {
		t.Fatalf("dense: residual %v expert %v", ResidualPushSnapshot(dense), ExpertPushSnapshot(dense))
	}
	both := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "granitemoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(both) {
		t.Fatal("routed file with a dense down stays residual_push false")
	}
}

func TestCloverMoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "clover_moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}, {Name: "blk.0.ffn_down_shexp.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestMinimax01Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "minimax-01", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestAfmoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "afmoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "afmoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("afmoe without dense coverage must stay residual_push false")
	}
}

func TestGrokSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "grok", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "grok", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("grok without dense coverage must stay residual_push false")
	}
}

func TestBeamSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "beam", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "beam", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("beam without dense coverage must stay residual_push false")
	}
}

func TestRnd1Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "rnd1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestLladaMoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llada-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestZaya1Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "zaya1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestInkling2Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "inkling2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestGrovemoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "grovemoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestMellumSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "mellum", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestMinimaxM2Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "minimax-m2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestSmallthinkerSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "smallthinker", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestMapleSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "maple", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestDbrxSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "dbrx", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
}

func TestErnie45MoeSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "ernie4_5-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "ernie4_5-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("ernie4_5-moe without dense coverage must stay residual_push false")
	}
}

func TestFlintSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "flint", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "flint", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 3072}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("flint without dense coverage must stay residual_push false")
	}
}

func TestDots1Snapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "dots1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "dots1", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("dots1 without dense coverage must stay residual_push false")
	}
}

func TestDeepseekSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}, {Name: "blk.1.ffn_down_shexp.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "deepseek", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("deepseek without dense coverage must stay residual_push false")
	}
}

func TestArcticSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "arctic", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "arctic", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("arctic without dense coverage must stay residual_push false")
	}
}

func TestJambaSnapshot(t *testing.T) {
	snap := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "jamba", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"1": {ExpertTensors: []TensorInfo{{Name: "blk.1.ffn_down_exps.weight"}}},
		},
	}
	if !ResidualPushSnapshot(snap) || !ExpertPushSnapshot(snap) {
		t.Fatalf("snapshot: residual %v expert %v", ResidualPushSnapshot(snap), ExpertPushSnapshot(snap))
	}
	bare := &Snapshot{Fingerprint: Fingerprint{Architecture: "jamba", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048}}
	if ResidualPushSnapshot(bare) {
		t.Fatal("jamba without dense coverage must stay residual_push false")
	}
}

func TestExpertPushSnapshot(t *testing.T) {
	moe := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "qwen3moe", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 768},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	info := SteerForSnapshot(moe)
	if info.ResidualPush {
		t.Fatal("qwen3moe residual_push must stay false")
	}
	if !info.ExpertPush {
		t.Fatal("qwen3moe expert_push should be true")
	}
	gptoss := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "gptoss", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2880},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	info = SteerForSnapshot(gptoss)
	if info.ResidualPush {
		t.Fatal("gptoss residual_push must stay false")
	}
	if !info.ExpertPush {
		t.Fatal("gptoss expert_push should be true")
	}
	gemma3 := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "gemma3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 6912},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
		},
	}
	info = SteerForSnapshot(gemma3)
	if !info.ResidualPush {
		t.Fatal("gemma3 residual_push should be true")
	}
	if info.ExpertPush {
		t.Fatal("gemma3 expert_push must stay false")
	}
	gemma4 := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "gemma4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 8192},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {
				Tensors:       []TensorInfo{{Name: "blk.0.ffn_down.weight"}, {Name: "blk.0.ffn_down_exps.weight"}},
				FFNDownNorms:  []float32{1, 2},
				ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}},
			},
		},
	}
	info = SteerForSnapshot(gemma4)
	if !info.ResidualPush {
		t.Fatal("gemma4 dense ffn_down should set residual_push")
	}
	if !info.ExpertPush {
		t.Fatal("gemma4 ffn_down_exps should set expert_push")
	}
	gemma3n := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "gemma3n", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8192},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
		},
	}
	info = SteerForSnapshot(gemma3n)
	if !info.ResidualPush {
		t.Fatal("gemma3n residual_push should be true")
	}
	if info.ExpertPush {
		t.Fatal("gemma3n expert_push must stay false")
	}
	deepseek := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {
				Tensors:      []TensorInfo{{Name: "blk.0.ffn_down.weight"}},
				FFNDownNorms: []float32{1, 2},
			},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	info = SteerForSnapshot(deepseek)
	if !info.ResidualPush {
		t.Fatal("deepseek2 lead dense should set residual_push")
	}
	if !info.ExpertPush {
		t.Fatal("deepseek2 ffn_down_exps/shexp should set expert_push")
	}
	noLead := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseek2", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 4096},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if SteerForSnapshot(noLead).ResidualPush {
		t.Fatal("deepseek2 without DenseFFNDown coverage must stay residual_push false")
	}
	glm := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "glm4moelite", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	if !SteerForSnapshot(glm).ResidualPush || !SteerForSnapshot(glm).ExpertPush {
		t.Fatal("glm4moelite lead dense and shexp/exps should set both steer flags")
	}
	glm4moe := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "glm4moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	if !SteerForSnapshot(glm4moe).ResidualPush || !SteerForSnapshot(glm4moe).ExpertPush {
		t.Fatal("glm4moe lead dense and shexp/exps should set both steer flags")
	}
	exaoneMoe := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "exaone-moe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	if !SteerForSnapshot(exaoneMoe).ResidualPush || !SteerForSnapshot(exaoneMoe).ExpertPush {
		t.Fatal("exaone-moe lead dense and shexp/exps should set both steer flags")
	}
	ocr := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "deepseekocr", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2816},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2}},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	if !SteerForSnapshot(ocr).ResidualPush || !SteerForSnapshot(ocr).ExpertPush {
		t.Fatal("deepseekocr lead dense and shexp/exps should set both steer flags")
	}
	glmOCR := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "glmocr", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 4608},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2, 3}},
		},
	}
	if !ResidualPushSnapshot(glmOCR) || ExpertPushSnapshot(glmOCR) {
		t.Fatal("glmocr is dense residual_push only")
	}
	llama4 := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 16384},
		Coverage:    Coverage{DenseFFNDown: true},
		Layers: map[string]LayerSnapshot{
			"0": {
				Tensors:      []TensorInfo{{Name: "blk.0.ffn_down.weight"}},
				FFNDownNorms: []float32{1, 2},
			},
			"1": {ExpertTensors: []TensorInfo{
				{Name: "blk.1.ffn_down_exps.weight"},
				{Name: "blk.1.ffn_down_shexp.weight"},
			}},
		},
	}
	info = SteerForSnapshot(llama4)
	if !info.ResidualPush {
		t.Fatal("llama4 dense interleave should set residual_push")
	}
	if !info.ExpertPush {
		t.Fatal("llama4 ffn_down_exps/shexp should set expert_push")
	}
	allMoE := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama4", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 8192},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{
				{Name: "blk.0.ffn_down_exps.weight"},
				{Name: "blk.0.ffn_down_shexp.weight"},
			}},
		},
	}
	if SteerForSnapshot(allMoE).ResidualPush {
		t.Fatal("llama4 all-MoE without DenseFFNDown coverage must stay residual_push false")
	}
}

func TestResidualPushSnapshotQwen2(t *testing.T) {
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "qwen2", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 18944},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2, 3, 4}},
		},
	}
	if !ResidualPushSnapshot(dense) {
		t.Fatal("dense qwen2 snapshot should allow residual_push")
	}
	moe := &Snapshot{Fingerprint: Fingerprint{Architecture: "qwen2moe", FeedForwardFrom: FeedForwardFromKV}}
	if ResidualPushSnapshot(moe) {
		t.Fatal("qwen2moe must refuse")
	}
	vl := &Snapshot{Fingerprint: Fingerprint{Architecture: "qwen2vl", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 18944}}
	if !ResidualPushSnapshot(vl) {
		t.Fatal("qwen2vl dense ffn_down should set residual_push")
	}
	vlMoe := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "qwen3vlmoe", FeedForwardFrom: FeedForwardFromTensor, FeedForwardLength: 2048},
		Layers: map[string]LayerSnapshot{
			"0": {ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}}},
		},
	}
	if ResidualPushSnapshot(vlMoe) {
		t.Fatal("qwen3vlmoe residual_push stays false")
	}
	if !ExpertPushSnapshot(vlMoe) {
		t.Fatal("qwen3vlmoe ffn_down_exps should set expert_push")
	}
}

func TestResidualPushSnapshotLlama(t *testing.T) {
	dense := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8},
		Layers: map[string]LayerSnapshot{
			"0": {Tensors: []TensorInfo{{Name: "blk.0.ffn_down.weight"}}, FFNDownNorms: []float32{1, 2, 3, 4, 5, 6, 7, 8}},
		},
	}
	if !ResidualPushSnapshot(dense) {
		t.Fatal("dense llama snapshot should allow residual_push")
	}
	if !SteerForSnapshot(dense).ResidualPush {
		t.Fatal("SteerForSnapshot dense")
	}
	if !SteerForLayerSnapshot(dense, dense.Layers["0"]).ResidualPush {
		t.Fatal("SteerForLayerSnapshot dense")
	}

	exps := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8},
		Layers: map[string]LayerSnapshot{
			"0": {
				Tensors:       []TensorInfo{{Name: "blk.0.ffn_gate_exps.weight"}, {Name: "blk.0.ffn_down.weight"}},
				ExpertTensors: []TensorInfo{{Name: "blk.0.ffn_down_exps.weight"}},
				FFNDownNorms:  []float32{1, 2, 3, 4, 5, 6, 7, 8},
			},
		},
	}
	if ResidualPushSnapshot(exps) {
		t.Fatal("expert llama snapshot must refuse")
	}

	gate0 := &Snapshot{
		Fingerprint: Fingerprint{Architecture: "llama", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8},
		Layers: map[string]LayerSnapshot{
			"0": {
				Tensors:      []TensorInfo{{Name: "blk.0.ffn_gate.0.weight"}, {Name: "blk.0.ffn_down.weight"}},
				FFNDownNorms: []float32{1, 2, 3, 4, 5, 6, 7, 8},
			},
		},
	}
	if ResidualPushSnapshot(gate0) {
		t.Fatal("ffn_gate.0 layout must refuse")
	}
}

func TestSteerForLayer(t *testing.T) {
	fp := Fingerprint{Architecture: "qwen3", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8}
	ok := LayerSnapshot{FFNDownNorms: []float32{1, 2, 3, 4, 5, 6, 7, 8}}
	if !SteerForLayer(fp, ok).ResidualPush {
		t.Fatal("dense norms should keep residual_push")
	}
	skipped := LayerSnapshot{FFNDownSkipped: SkipAxisMismatch, FFNDownShape: []uint64{8, 4}}
	if SteerForLayer(fp, skipped).ResidualPush {
		t.Fatal("skipped ffn_down must clear residual_push")
	}
	empty := LayerSnapshot{}
	if SteerForLayer(fp, empty).ResidualPush {
		t.Fatal("missing norms must clear residual_push")
	}
	llama := Fingerprint{Architecture: "llama", FeedForwardFrom: FeedForwardFromKV, FeedForwardLength: 8}
	if SteerForLayer(llama, ok).ResidualPush {
		t.Fatal("llama fingerprint-only SteerForLayer stays false")
	}
}

func TestNemotronHMoeRecurrentSnapshot(t *testing.T) {
	t.Parallel()
	on := &Snapshot{Fingerprint: Fingerprint{Architecture: "nemotron_h_moe"}, Coverage: Coverage{DenseFFNDown: true}}
	if !ResidualPushSnapshot(on) {
		t.Fatal("indexed ssm_out should set residual push")
	}
	off := &Snapshot{Fingerprint: Fingerprint{Architecture: "nemotron_h_moe"}, Coverage: Coverage{DenseFFNDown: false}}
	if ResidualPushSnapshot(off) {
		t.Fatal("fingerprint-only nemotron_h_moe stays false")
	}
}
