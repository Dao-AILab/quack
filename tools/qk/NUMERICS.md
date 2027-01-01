# Debug a mismatch

```bash
python -m tools.qk numerics compare got.npy ref.npy --tile 128 64 --atol 1e-6 --rtol 1e-4
python -m tools.qk numerics compare scale.npy ref_scale.npy --bitwise
python -m tools.qk numerics probe cancellation rows.npy --width 192
```

`compare` accepts arrays or dense torch tensors in Python. No broadcasting.
Defaults are exact; tolerances are relative to the reference, NaNs fail unless
`--equal-nan`. Inspect the first mismatch, bounds, hottest tiles and largest errors.
ULPs use like-typed finite mismatches. Equal unordered values suggest a permutation
(checked on up to 1M exact finite mismatches). Bitwise mode requires identical
dtypes and compares storage, including signed zeros and NaN payloads. For packed
FP4 the unit is a byte, not a decoded value. Compare scales separately.

Probes: `onehot` is an identity; `coordinates` stores a column index as successive
rows of base-128 digits, least significant first. `poison` extends these rows with
NaNs through the next `--block` boundary. Pass the original width to the kernel.
`edges` exercises tails and nonfinites. `cancellation` uses FP32 product rows from
`bwm-k96` to expose changes of rounding order; it isn't an MMA simulator.

## Shrink and replay

Save as `case.py`, replacing the example with your specific failure predicate:

```python
import numpy as np


def fails(inputs, config):
    a = inputs["a"][0]
    width = config["width"]
    acc = np.float32(0)
    for k in range(0, len(a), width):
        acc = np.float32(acc + a[k : k + width].sum(dtype=np.float64))
    return acc == 0 and a.sum(dtype=np.float64) == 1
```

```bash
python -c 'import numpy as np; np.savez("in.npz", a=np.load("rows.npy"))'
python -m tools.qk numerics minimize in.npz case:fails repro.npz \
  --config '{"width":96,"split":8}' --defaults '{"width":64,"split":1}' --axes '{"a":"mk"}'
python -m tools.qk numerics replay repro.npz case:fails
```

Share the archive **and the trusted predicate**. Save BF16/FP8/FP4 with
`as_numpy(t, raw=True)` and restore dtype, device and strides in the predicate.
Return `False` for invalid candidates; exceptions propagate. The reducer tries
defaults, trims linked prefixes (`{"a":"mk","b":"nk"}`, `-` keeps an extent),
then zeros progressively smaller chunks across inputs. `budget_exhausted` means
the `--max-calls` limit was reached; even a finished reduction is greedy.

Use [NumPy isclose](https://numpy.org/doc/stable/reference/generated/numpy.isclose.html)
for tolerances. Like [PyTorch's FX minifier](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/fx_minifier.py),
recheck each reduction, but shrink operands instead of graph nodes.
