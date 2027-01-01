# Do two CuTe copies agree?

```bash
echo '{"shape":[32,32],"strides":[1,32],"bits":32,"tv":[[32,32],[32,1]]}' > /tmp/a.json
echo '{"shape":[32,32],"strides":[1,32],"bits":32,"tv":[[32,32],[32,1]],"sw":[3,4,3]}' > /tmp/b.json
python -m tools.qk layout /tmp/a.json /tmp/b.json
```

Here `(0,1)` moves from bit 1024 to 1152, but the same lane and slot own it.
The swizzle removes an estimated 8-way conflict. Compare both ends of a copy.
With one file, inspect coverage and access costs. `--dump` includes the maps.

Capture during CuTe tracing, before the static objects go out of scope:

```python
from tools.qk.layout import from_cute, compare


def capture_store(smem, tiled_copy):
    return from_cute(smem, copy=tiled_copy, side="dst")  # JSON serializable
```

`side` selects the source or destination thread/value (TV) layout. For a store,
`dst` describes memory and `src` register ownership; reverse for a load. Use
the same side in both captures. A tensor supplies width and pointer swizzle.
For a bare layout, supply `bits=` and any byte-domain pointer `sw=` explicitly.
A composed layout's own swizzle acts on element indices.

* `shape` and `strides` are congruent nested arrays or scalars, first leaf fastest.
  Top-level modes are coordinate axes; include stages. `offset` is in elements,
  before XOR `sw: [B,M,S]` (`sw_unit` defaults to `byte`). Static nonnegative
  strides and power-of-two widths from 1 to 128 bits; at most 2²⁰ entries.
* `tv: [[thread_shape,value_shape],[thread_stride,value_stride]]` maps to logical
  ordinals. With a tiler, `tiles` and `reps` are `[shape,strides]` per tiled mode.
  `from_cute` uses `cute.complement` for repetitions. `equivalent` compares bit
  addresses and, if supplied, thread/slot order. `same_owners` ignores slot order.
  Wider elements split low bits first on the differing mode (`--pack-axis` to
  override). Both layouts can have the same aliases or holes; inspect coverage.
* `access` models ordinary aligned vectors up to 128 bits, 32 B global sectors
  and 128 B SMEM phases with same-word broadcasts. Not measured traffic. Matrix
  atoms tagged `matrix: true` omit these estimates: they have special lane mappings.

Reuse [CuTe's static properties](https://github.com/NVIDIA/cutlass/blob/main/python/CuTeDSL/cutlass/cute/atom.py)
and enumerate on the CPU as in `epi-layout` and `solver`. Unlike
[Triton LinearLayout](https://github.com/triton-lang/triton/blob/main/include/triton/Tools/LinearLayout.h),
this doesn't require power-of-two extents. Use [CuTe diagrams](https://github.com/NVIDIA/cutlass/blob/main/include/cute/util/print_latex.hpp)
for pictures instead of counterexamples.
