# Dispatch (`quack.dispatch`)

How a quack op picks its kernel and launches it, the same way in eager mode, under
`torch.compile` and under `cpp_wrapper`, without running Python on the common call.

## The problem

Every call to an op needs a **decision** and a **launch**. The decision is: which
compiled kernel (they are specialized on dtype, width, vector size, tiling, ...) and how
the op's arguments bind to it. It depends on things only a live call has: pointer
alignment, strides, sizes.

* Deciding in Python on every call is simple and costs microseconds per op, which is
  more than many of these kernels take, and inside a compiled graph it also means
  re-entering Python.
* Deciding while `torch.compile` traces is free at run time, but a trace does not know
  alignment or strides, and whatever it does read (a batch size, a scalar) becomes a
  guard that recompiles the graph when it changes.
* Deciding in C++ would mean a second implementation of logic that lives in Python next
  to the kernels: configs, heuristics, autotuning.

## The design

**Python decides; a native table remembers.** The decision logic stays in Python, in one
place per op. A native runtime computes a **key** from the live arguments, looks it up,
and on a hit binds the arguments and launches, with no Python. On a miss it asks Python
once and stores the answer.

```
call ──► key (from live arguments) ──► table ──► hit:  bind + launch
                                         └────► miss: resolve(key) in Python, once
```

Five rules follow from wanting that cache to be correct and small.

1. **`resolve` sees only the key.** A cache is correct only if equal keys mean equal
   decisions. Rather than rely on review to keep it so, the function that decides is
   handed the decoded key and nothing else: it cannot read what the key leaves out.

2. **The key holds what a decision can depend on, and no more.** Everything about a
   call is in the key unless the op says otherwise, so the default is safe. The op then
   removes what its decision does not read, because each distinct key costs a Python
   call and a table entry:
   * a size declared `FREE` (a batch size) is reduced to *which other free sizes it
     equals*, which is all a shape check needs;
   * a size declared `bins(...)` is reduced to its bucket, for decisions that depend on
     the regime rather than the value;
   * strides and pointers appear as their power-of-two divisibility, because that is
     what a kernel's vector width requires of them;
   * a scalar that only reaches the kernel (`eps`) is declared pass-through and
     forwarded at launch.

3. **The kernel says how it reads its tensors, once.** Which dim must have unit
   stride and what the pointer must be aligned to is stated where the kernel is
   compiled, and nowhere else. `resolve` chooses a kernel; the runtime checks the
   call's tensors against what that kernel says. An input that does not fit is copied
   and the call served as a call of its own. An output that does not fit is an error.

4. **What is left goes to the op's body.** A bad call wants an error message and an
   empty one a fill, and those need the real tensors. For such keys `resolve` returns
   `BODY` and the op's Python function runs. The body does not choose a kernel either:
   it hands what is left to launch back with `op.launch(...)`.

5. **Nothing is decided at trace time.** The compiled graph contains the op and its
   arguments. There is nothing to guard on, so a new batch size, bucket or alignment
   never recompiles a graph; and nothing process-local is baked into it. (GEMM has one
   exception, for reduce sinks; see below.)

## Declaring an op

```python
from quack.compile_utils import KernelSpec, Layout, compile_kernel
from quack.dispatch import FREE, NOOP, Dispatch, Launch, key_vecsize
from quack.dispatch import arg as op_arg

class Softmax(TableReduction, KernelSpec):
    @staticmethod
    def signature(dtype, out_dtype, N, vecsize):      # the kernel's parameters, in order
        row = Layout(div=vecsize)                     # unit stride along N, vecsize-aligned
        return row.of(dtype, ("M", N)), row.of(out_dtype, ("M", N))

    @staticmethod
    @jit_cache
    def compile(dtype, out_dtype, N, vecsize):
        params = Softmax.signature(dtype, out_dtype, N, vecsize)
        return compile_kernel(Softmax(dtype, N, vecsize=vecsize), params)

def _softmax_fwd_resolve(k):                 # k: one TensorKey per tensor argument
    x, out = k.x, k.out
    assert x.ndim == 2 and out.same_shape(x), "out must match x shape"
    if x.empty:
        return NOOP                          # nothing to launch
    N = x.size(1)                            # exact, so it is in the key
    ...
    kernel = Softmax.handle(dt, odt, N, key_vecsize(N, x, out))   # named, not built yet
    return Launch(kernel, (op_arg("x"), op_arg("out")))

@cute_op("quack::_softmax_fwd", mutates_args={"out"},
         dispatch=Dispatch(_softmax_fwd_resolve, dims={"x": {0: FREE}, "out": {0: FREE}}))
def _softmax_fwd(x, out):                    # the body: nothing of softmax's own
    _softmax_fwd.launch(x, out)
```

* **`Dispatch(resolve, dims=, pass_scalars=)`** is the key declaration of rule 2. Reading
  a `FREE` or bucketed size with `t.size(d)` raises `DynamicDim`: an op cannot depend by
  accident on a size it declared irrelevant. `t.rep(d)` gives a bucket's representative
  (its upper edge), for decisions made per bucket.
* **Signatures** may have defaults, and callers may use keyword arguments. Parameters
  must also be passable positionally: the runtime rejects keyword-only schemas.
* **`signature`** is the layout statement of rule 3: a `Param` per tensor (`Layout.of`),
  `None` for an optional tensor the kernel is built without, and a compile-time stand-in
  for a scalar. A name in a shape is a run-time size; the same name twice says the sizes
  are equal. `compile` builds the kernel's fake tensors from it, and `handle` pairs it
  with the kernel before the kernel exists, so that a call that does not fit never pays
  for a compile.
* **`resolve(key)`** returns `Launch(kernel, args)`, `NOOP` or `BODY`. A `Launch` argument
  is `arg(name)`, `scalar(name)`, a constant, or a flat tuple of those. It reads layout
  only to *choose*: `key_vecsize` picks the widest vector the call's alignment allows,
  and whether the call fits the kernel it chose is the runtime's check. It may also
  raise: an error is the right answer for some keys, and it is not cached, so every such
  call raises.
* **The body** is the decorated function. `op.launch(...)` resolves and launches the
  call, copying inputs that do not fit, and raises if it still is not one to launch. It
  never re-enters the body.
* **An explicit config** is an argument of the op like any other, so it is part of the
  key. rmsnorm's autotuned entry points (`rmsnorm_fwd_tuned`, ...) sit on top of the
  op: they pass the config they are trying as a string, `resolve` reads it back, and a
  tuned call is copied, checked and launched exactly as an untuned one.
* **Functional ops** (`functional_op`) return fresh tensors instead of filling the
  caller's: their `Launch` lists `outs=(Out(like="x"), ...)`, bound with `out(i)`, and
  the runtime allocates them. `functional_launch` derives this from the mutating op's
  `resolve`, so the two forms share one decision.

### What a `TensorKey` knows

dtype, rank, device, pointer alignment (bytes, capped at 256), whether the tensor is
empty or contiguous, whether it shares storage with an earlier argument, and per dim a
size (exact, or reduced as declared) and the stride's divisibility. The helpers are the
key-side twins of the ones eager code uses on tensors: `key_vecsize` for
`common_vecsize`, and `fits(div, leading_dim)` for the `make_fake_tensor` contract, which
is what `Layout.admits` asks. A contiguous tensor counts as having unit stride on its
last dim: torch calls a tensor contiguous whatever the stride of a dim that holds one
element, and the key cannot see that of a `FREE` dim. The other strides are checked as
they are, because a kernel that hands the tensor to the hardware (TMA) needs the real
row pitch even for one row.

A kernel still checks its own contract when called. If a recorded launch is ever
rejected, the runtime raises (`kernel rejected a call its key resolved to`) and does not
fall back: it means `resolve` chose a kernel that is not valid for every call with that
key, and that has to be fixed, not hidden.

### Overlapping tensors

An output must not overlap another argument, or itself (rows of an `expand`ed tensor).
The one exception is in-place use an op names: the output is the *same view* as an
input, as with cross-entropy's `dx is x`. Any other overlap is undefined: thread blocks
read and write in no fixed order, so the result depends on scheduling. Clone the input.

Nothing checks this, on purpose. The key says whether two arguments share a storage
buffer, which an op uses to recognise its in-place case, but not whether their memory
ranges overlap: that needs each tensor's extent on every call. Rejecting whatever shares
a buffer would refuse two disjoint slices of one, which is ordinary use.

## Two runtimes

| `QUACK_DISPATCH` | Runtime |
|---|---|
| `auto` (default) | native; if it cannot be built or loaded, warn and use Python |
| `native` | native, required: an op it cannot serve is an error (for CI) |
| `python` | Python only (needs no compiler) |

**The native runtime** (`_dispatch.cpp`) is written against PyTorch's stable ABI and
driven through ctypes. That choice is about deployment: it builds with a plain C++17
compiler in a few seconds, needs neither pybind11 nor `Python.h`, and so is not tied to
a Python version. The API surface it leaves has consequences worth knowing:

* An op's implementation there is a bare function pointer, so per-op state sits behind
  generated trampolines, at most 256 of them; an op past that is served by Python.
* A Python exception cannot cross it. In eager the original is kept and re-raised; **from
  inside a compiled graph it arrives as a `RuntimeError`** carrying the original type
  name and message.
* The stable ABI cannot bump version counters. For mutating ops, both the decorated
  function and direct `torch.ops.quack.<op>(...)` bump versions after a successful
  eager call. Compiled graphs use the private `<op>__dispatch` kernel directly:
  AOT autograd accounts for the mutation, with no Python callback on a hit.

**The Python runtime** computes the same keys and interprets the same launch recipes. It
exists so that the package works without a compiler, on torch below 2.14 and on Windows
(where the extension is not built yet), with an identical traced graph; and it is what
`op.launch(...)` uses. It looks a key up by the raw tensor metadata the key is a function
of, so a repeated call shape skips the encoding.

Measured on a B200, softmax, per op: native 7.9 µs eager, about 7 µs in a compiled graph
and 4.7 µs under `cpp_wrapper`; Python 10.8 µs eager and 12-14 µs in a compiled graph.

**Binding is lazy.** Importing an op's module only defines the op: schema, fake, and a
Python implementation registered for every backend. Nothing is built or loaded, because
importing quack should not cost a compiler run. The op's first use builds or loads the
extension (cached with the compiled kernels, in `QUACK_CACHE_DIR/dispatch`, or in
`QUACK_DISPATCH_BUILD_DIR`) and registers the native implementation for CUDA, which
takes precedence from then on. Tensors on other devices keep reaching the Python one,
whose key cannot describe them, so the body reports them.

The extension is cached as a kernel object is. Processes that start together build it
once, under the kernel cache's file lock; the rest wait and load the result. A binary
that does not load on this machine is replaced, not reported.

## GEMM

`quack::gemm_epi_n` serves element-mode calls: 2D and batched, `varlen_m`, blockscaled
inputs, row / column / tile operands, aux outputs and reduce sinks. Other calls (operand
transforms, `varlen_k`, gather, split-K, in-place `C is D`, mutated
operands) stay Python custom ops. A tuned `varlen_m` call with no config, sinks or
explicit `m_bins` also uses the ordinary op: it needs the real sequence lengths to tune.

**`resolve` plans on stand-ins.** GEMM's rules are long and live in each mod's planner.
Restating them over keys would be a second copy to keep in step. Instead `resolve` turns
the key into stand-in tensors (the call's real shapes, unit strides exactly where the
call has them, a line of memory each) and runs the planner on them, so a call is
validated and laid out as eager would, at its real N, K and batch size. `resolve` itself
checks only what planning cannot see:

* no output shares storage with another argument;
* every bound tensor meets its slot's layout contract (`TensorKey.fits`);
* the only reduced size is M, planned at a value no exact size of the call equals, so a
  dim that should have been M cannot pass for it.

For blockscaled inputs the planner checks logical K and both scale shapes using one
expanded scale atom per operand. A contiguous scale tensor proves the atom layout;
pitched scales use the Python body. Packed FP4 and E8M0 cross Inductor as `uint8` views.
`arg.view_dtype` restores their DLPack types without copying the data.

An epilogue op states the layout of its tensor once, in `host_layout`, next to the fake
tensor it is compiled for (`host_fake_arg`), which is built from it. The launch binds
the caller's tensor on that layout. An op whose class overrides one of the two without
the other has not said how its argument is laid out, and its calls take the body.

A call the planner rejects resolves to `BODY`, and the ordinary Python GEMM reports the
error against the real tensors. That includes a contiguous but misaligned input, which is
not copied to an aligned buffer: a slice starting one bf16 element into a buffer fails
the 16-byte alignment requirement even though it is contiguous. Use `x.clone()` for such
a slice; `x.contiguous()` returns the same view.

**M in the key.** With a config given, no decision depends on M, so M is `FREE` on every
tensor that carries it. Without one, the config depends on M's regime, so M is bucketed
by `m_bins` and the config is chosen (or tuned) at the bucket's upper edge, where it is
valid for every M in the bucket; `m_bins=()` keeps M exact. Exceptions:

* Reduce sinks are allocated in the graph and shaped by the config, so a call with sinks
  must fix its config while tracing. This is the one decision still made at trace time.
* A sink whose shape depends on M other than by containing it (per-M-tile partials)
  can only be validated against an exact M, so M stays exact. A sink says which dims of
  its buffer are M (`sink_m_dims`); one that does not say is treated the same way.
* A custom `host_validate` hook may require, for example, that M be a multiple of 64.
  These calls keep M exact rather than validating a stand-in size.
* Blockscaled A has `ceil(M / 128)` scale rows (plus padding for ragged sequences).
  Dispatch keeps M exact to validate this relation. Tuning still shares decisions
  across M buckets, keyed by logical K and both format names, not just storage dtypes.

The batch size and the `varlen_m` sequence count are exact in the key: a new value costs
one `resolve`, never a recompile.

**Why the outputs are arguments.** The op mutates outputs that the graph allocates,
rather than returning them, because a GEMM has a variable number of outputs and an op
returning a list is called back through Python by Inductor.

## Operating notes

* **`--async-compile`.** An eager caller sees `CompilePending` and is retried as usual.
  Inside a compiled graph nothing above can retry, so `resolve` and bodies wait on the
  compile pool.
* **The table.** `DispatchOp.set_max_entries(n)` bounds it (default 4096; when full the
  least recently used quarter goes) and `clear()` empties it. Whatever an entry was
  derived from clears it too: clearing a kernel jit cache clears every op's entries, and
  clearing GEMM's tuned configs clears GEMM's.
* **Looking inside.** `quack.dispatch.runtime.OPS[name].stats()` reports hits, misses and
  body calls. A test of an op should assert that its common call is a hit.
* **Threads.** What crosses the native boundary for a call (a kept exception, whether an
  eager caller can retry) is per thread.

## An op without `dispatch=`

`dispatch=` is opt-in. A new op needs none of the above: write one function that
validates, picks the kernel and launches it, and decorate it with `@cute_op(...)`.

* **Eager:** the function is called directly, with no dispatcher in between.
* **`torch.compile`:** the op is recorded as a Python custom op with a no-op fake, and
  every call in the compiled graph goes back into Python, `cpp_wrapper` included: about
  20 µs for a softmax-sized op.

That is correct everywhere, and the right place to start. `QUACK_DISPATCH` has no effect
on such an op. The rotary ops, `split_k_reduce_out` and the Hadamard transform are
served this way today.

### Porting an op

Opting in is incremental, and the op works after each step:

1. Decide the key: which dims are batch-like (`FREE`), which drive a policy (`bins`),
   which scalars only reach the kernel (`pass_scalars`).
2. State the kernel's parameters once, in a `signature`, and build its fake tensors
   from that in `compile`.
3. Write `resolve(k)`: return `Launch(handle, args)` for a call the kernel computes, and
   `BODY` for everything else. Layout is not its business beyond choosing a kernel.
4. Add `dispatch=Dispatch(resolve, ...)` to `@cute_op`. The decorated function becomes
   the body as it is: it already picks and launches a kernel, which serves a `BODY` key.
5. Reduce the body to errors and special results, ending in `op.launch(...)`, so that
   the kernel is chosen in one place. Every ported op is in this state.
6. Test against a float32 reference in eager and compiled modes, and assert on
   `stats()` that the common call is a hit.

## Code map

| File | Role |
|---|---|
| `quack/compile_utils.py` | What kernels declare: `Layout`, `Param`, `compile_kernel`, `KernelSpec` / `KernelHandle` |
| `spec.py` | What ops declare: `Dispatch`, `Launch`, `arg` / `scalar` / `out` / `Out`, `FREE` / `bins`, `NOOP` / `BODY`, `functional_launch` |
| `key.py` | The key: `KeyLayout.encode` / `decode`, `TensorKey`, `KeyView` |
| `runtime.py` | `DispatchOp`: registration, misses (`Launch` → recipe), the eager entry point, and the Python runtime |
| `native.py` | Build and load of the extension, and the wire format shared with it |
| `_dispatch.cpp` | The native runtime: key, table, launch, output allocation |

The key is computed in two places, `KeyLayout.encode` and `NativeOp::make_key`, which
must agree token for token; `tests/dispatch/test_dispatch_key.py` compares them and the
constants the two sides share.

## Limits

* `rmsnorm_bwd_f_dual` is not ported: its decision depends on a dtype argument, which
  the key cannot hold yet.
* Before SM100 a GEMM with the dynamic scheduler needs a semaphore buffer per call, so
  it resolves to `BODY` (the linear backward on an H100).
* No Windows build of the extension. One binary under several torch versions is
  untested; the build cache is keyed by torch version, tvm_ffi version and CPU
  architecture.
* Run so far with the native runtime on B200 (SM100), H100 (SM90), Jetson Thor (SM110,
  ARM64), GB300 (SM103, ARM64) and RTX 5090 (SM120), on torch 2.15, and with two GPUs of
  one kind in a process. Not tried: GPUs of different architectures in one process,
  torch below 2.14, free-threaded Python.
