# Which tests request this kernel?

```bash
python -m tools.qk coverage record --capture out/before -- tests/test_rmsnorm.py -n 4 --dist worksteal
# Edit tests, keeping compiler, kernels and target fixed.
python -m tools.qk coverage record out/after -- tests/test_rmsnorm.py -n 4 --dist worksteal
python -m tools.qk coverage compare out/before out/after --fail-on-change
python -m tools.qk coverage subset out/before
python -m tools.qk coverage replay out/before --trusted
```

Record into a **new** directory. `coverage.json` maps pytest node IDs to
`jit_cache` specialization hashes and hashes to compiler names and arguments.
`pytest.log` contains the test output. `compare` suggests `restore_nodes` for
dropped requests. `subset` greedily removes redundant nodes. Unkeyable requests
are always retained and set `complete: false`; `--fail-on-change` fails for
incomplete comparisons as well as added/dropped keys.

This is **JIT request coverage**, not launch or runtime coverage. It includes
JIT memory hits but misses calls served entirely by higher dispatch, tuning or
plan caches, pre-bound compilers, collection and subprocesses. Scheduling can
change which test makes a request. Rerun the proposed subset and compare again;
keep numerical tests for data, tails and wave counts even with identical keys.
Recording deliberately doesn't clear runtime caches between tests.

Only `record --capture` saves compiler arguments. **Pickles and imported code
can execute arbitrary code.** Only replay your own trusted directories with a
compatible target and import path. `--sha FULL_HASH` selects one key (repeatable).
Replay checks compiler origin and key, then compiles from current source without
launching kernels or populating the outer cache. Check `missing`, `failed`,
`fallbacks` and `retry_nodes`. Incomplete replay exits 1.

Like [coverage.py contexts](https://coverage.readthedocs.io/en/latest/contexts.html),
we associate observations with pytest items. Instead of tracing lines or restoring
[compiler cache artifacts](https://github.com/pytorch/pytorch/blob/main/torch/compiler/_cache.py),
use QuACK's [key and compiler lookup](../../quack/cache/jit.py) and
[xdist worker files](https://pytest-xdist.readthedocs.io/en/stable/how-to.html#creating-one-log-file-for-each-worker).
