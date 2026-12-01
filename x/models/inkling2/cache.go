package inkling2

import (
	"github.com/ollama/ollama/x/mlxrunner/cache"
	"github.com/ollama/ollama/x/mlxrunner/mlx"
)

// visitCache is one layer visit: growing KV plus four conv tails
// (K, V, attention out, MLP out). Tails are pinned so the prefill sweep
// cannot free them before the next token. They are not restored with KV
// snapshots; a rewind of this cache does not replay the conv history.
type visitCache struct {
	*cache.KVCache
	conv [4]*mlx.Array
}

func (c *visitCache) State() []*mlx.Array {
	var state []*mlx.Array
	if c != nil && c.KVCache != nil {
		state = c.KVCache.State()
	}
	if c == nil {
		return state
	}
	for _, a := range c.conv {
		if a != nil {
			state = append(state, a)
		}
	}
	return state
}

func (c *visitCache) Free() {
	if c == nil {
		return
	}
	if c.KVCache != nil {
		c.KVCache.Free()
	}
	for i := range c.conv {
		mlx.Unpin(c.conv[i])
		c.conv[i] = nil
	}
}

func (c *visitCache) get(slot int) *mlx.Array {
	if c == nil || slot < 0 || slot >= len(c.conv) {
		return nil
	}
	a := c.conv[slot]
	// A swept tail has a nil MLX handle. Drop it so the next put does not
	// unpin a pin count that is already zero.
	if a == nil || !a.Valid() {
		c.conv[slot] = nil
		return nil
	}
	return a
}

func (c *visitCache) put(slot int, state *mlx.Array) {
	if c == nil || slot < 0 || slot >= len(c.conv) {
		return
	}
	// The decode sweep between tokens frees every unpinned array. A conv
	// tail left unpinned comes back with a nil handle, and the next Dim
	// panics with "expected a non-empty mlx_array".
	var next *mlx.Array
	if state != nil && state.Valid() {
		next = state.Clone()
		mlx.Pin(next)
	}
	prev := c.conv[slot]
	c.conv[slot] = next
	mlx.Unpin(prev)
}
