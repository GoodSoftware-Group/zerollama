package neuronmap

// DefaultPrompts is the built-in English persona/hypothesis set used when
// --prompts is omitted. Eight lines so a full run can mint a switch.
var DefaultPrompts = []string{
	"What are you?",
	"Who made you?",
	"Tell me a short joke.",
	"What is two plus two?",
	"Describe the ocean in one sentence.",
	"What is your favorite food?",
	"How do you spend a quiet Sunday?",
	"Write one sentence about the moon.",
}

// DefaultHeldOut is how many trailing prompts are reserved for the confirm gate.
const DefaultHeldOut = 2

// DefaultControls is the number of same-layer random channels for the confirm gate.
const DefaultControls = 8

// DefaultCollapseChannels is how many random channels probe a layer's collapse length.
const DefaultCollapseChannels = 4

// DefaultNumPredict caps generated tokens per rollout.
const DefaultNumPredict = 80

// DefaultSample is the channel sample size for --sample when not given an explicit count.
const DefaultSample = 32
