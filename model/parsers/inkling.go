package parsers

import (
	"strings"

	"github.com/ollama/ollama/api"
)

const (
	inklingChannelContent = iota
	inklingChannelThinking
	inklingChannelDrop
)

// InklingParser splits Inkling-2 role and content tags out of the reply.
// Untagged text stays in the answer. Thinking lives in <|content_thinking|>.
type InklingParser struct {
	buf     strings.Builder
	channel int
}

func (p *InklingParser) Init([]api.Tool, *api.Message, *api.ThinkValue) []api.Tool {
	p.buf.Reset()
	p.channel = inklingChannelContent
	return nil
}

func (p *InklingParser) HasToolSupport() bool { return false }

func (p *InklingParser) HasThinkingSupport() bool { return true }

func (p *InklingParser) PreservedTokens() []string { return inklingControlTags }

func (p *InklingParser) ThinkingClose() []string { return nil }

func (p *InklingParser) Add(s string, done bool) (string, string, []api.ToolCall, error) {
	p.buf.WriteString(s)
	acc := p.buf.String()
	var content, thinking strings.Builder
	for {
		idx, tag := earliestInklingTag(acc)
		if idx < 0 {
			hold := inklingTagOverlap(acc)
			if done {
				hold = 0
			}
			writeInklingChannel(&content, &thinking, p.channel, acc[:len(acc)-hold])
			acc = acc[len(acc)-hold:]
			break
		}
		writeInklingChannel(&content, &thinking, p.channel, acc[:idx])
		acc = acc[idx+len(tag):]
		p.channel = inklingChannelFor(tag)
	}
	p.buf.Reset()
	p.buf.WriteString(acc)
	return content.String(), thinking.String(), nil, nil
}

var inklingControlTags = []string{
	"<|content_thinking|>",
	"<|content_text|>",
	"<|content_invoke_tool_json|>",
	"<|content_image|>",
	"<|content_xml|>",
	"<|content_model_end_sampling|>",
	"<|end_message|>",
	"<|message_model|>",
	"<|message_user|>",
	"<|message_system|>",
	"<|message_tool|>",
	"<|unused_200054|>",
}

func inklingChannelFor(tag string) int {
	switch tag {
	case "<|content_thinking|>":
		return inklingChannelThinking
	case "<|content_text|>":
		return inklingChannelContent
	default:
		return inklingChannelDrop
	}
}

func writeInklingChannel(content, thinking *strings.Builder, channel int, text string) {
	switch channel {
	case inklingChannelThinking:
		thinking.WriteString(text)
	case inklingChannelContent:
		content.WriteString(text)
	}
}

func earliestInklingTag(s string) (int, string) {
	best := -1
	tag := ""
	for _, candidate := range inklingControlTags {
		i := strings.Index(s, candidate)
		if i >= 0 && (best < 0 || i < best || (i == best && len(candidate) > len(tag))) {
			best = i
			tag = candidate
		}
	}
	return best, tag
}

func inklingTagOverlap(s string) int {
	best := 0
	for _, tag := range inklingControlTags {
		if n := overlap(s, tag); n > best {
			best = n
		}
	}
	return best
}
