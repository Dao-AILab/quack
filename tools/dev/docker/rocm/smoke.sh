#!/usr/bin/env bash
# Smoke test for the ROCm dev image (Dockerfile.rocm) on one gfx942/gfx950 GPU. Run it as
# yourself, the way the image is meant to be used, from the repo root on the GPU host:
#
#   docker run --rm --init --ipc=host --device /dev/kfd --device /dev/dri \
#     --group-add "$(getent group video | cut -d: -f3)" --group-add "$(getent group render | cut -d: -f3)" \
#     --security-opt seccomp=unconfined --cap-add SYS_PTRACE --user "$(id -u):$(id -g)" \
#     -e HOME=/tmp -e ROCR_VISIBLE_DEVICES=N -v "$PWD:/src:ro" \
#     tridao/quack-kernels-dev:YY.MM.DD-rocm bash /src/tools/dev/docker/rocm/smoke.sh
#
# Pick an idle N (`amd-smi metric -m` shows free VRAM). Checks: device visibility, hipcc
# for every target, rocprofv3, rocgdb, amd-smi, torch (hipBLASLt GEMM, SDPA, MIOpen conv),
# Triton, FlyDSL, AITER (incl. FlyDSL-backed ops and the CK modules that need the torch-ABI
# shim), TileLang, and `pip check`. Exits non-zero if any check fails.
set -u
fails=0
pass() { echo "[ok]   $*"; }
fail() { echo "[FAIL] $*"; fails=$((fails + 1)); }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$work" || exit 1

echo "user $(id -u):$(id -g) groups $(id -G) ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-unset}"
n=$(rocminfo 2>/dev/null | grep -cE 'Name: +gfx')
[[ $n == 1 ]] && pass "one GPU visible ($(rocminfo | grep -m1 -oE 'gfx[0-9a-z]+'))" ||
    fail "visible GPUs: $n (set ROCR_VISIBLE_DEVICES; check --device and --group-add)"

cat > t.hip <<'HIP'
#include <hip/hip_runtime.h>
#include <cstdio>
__global__ void add(float* a, int n) { int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) a[i] += 1.f; }
int main() {
  int n = 1 << 20; float* a; (void)hipMalloc(&a, n * 4); (void)hipMemset(a, 0, n * 4);
  add<<<n / 256, 256>>>(a, n); float h; (void)hipMemcpy(&h, a + 777, 4, hipMemcpyDeviceToHost);
  hipDeviceProp_t p; (void)hipGetDeviceProperties(&p, 0); printf("%s %s\n", p.gcnArchName, h == 1.f ? "OK" : "BAD");
}
HIP
IFS=';' read -ra archs <<< "${GPU_ARCHS:-gfx942;gfx950}"
out=$(hipcc "${archs[@]/#/--offload-arch=}" -O2 t.hip -o t 2>/dev/null && ./t)
[[ $out == *OK ]] && pass "hipcc ${archs[*]}: $out" || fail "hipcc: ${out:-compile/run failed}"
rocprofv3 --kernel-trace --stats -d prof -o run -- ./t >/dev/null 2>&1 && [[ -s prof/run_results.db ]] &&
    pass "rocprofv3 kernel trace ($(sqlite3 prof/run_results.db 'select count(*) from rocpd_kernel_dispatch') dispatches)" ||
    fail rocprofv3
v=$(rocgdb --version 2>/dev/null | head -1); [[ -n $v ]] && pass "$v" || fail rocgdb
amd-smi version >/dev/null 2>&1 && pass amd-smi || fail amd-smi

# Python checks live in a file: Triton and FlyDSL read their kernels' source.
cat > checks.py <<'PY'
import traceback, torch, torch.nn.functional as F

def check(name, fn):
    try:
        print(f"[ok]   {name}: {fn()}")
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {str(e).splitlines()[0][:200] if str(e) else ''}")
        traceback.print_exc(limit=2)

def rel(a, b):
    return ((a.float() - b.float()).abs().max() / b.float().abs().max()).item()

print(f"[info] torch {torch.__version__} hip {torch.version.hip} {torch.cuda.get_device_name(0)}")

def gemm():  # correctness only: GPUs on shared hosts are often busy, so no timing
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    err = rel((x @ x)[:64], x[:64].float() @ x.float()); assert err < 1e-2, err
    return f"relerr {err:.2g}"
check("bf16 GEMM (hipBLASLt)", gemm)

def sdpa():
    q, k, v = (torch.randn(2, 16, 1024, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    err = (o.float() - F.scaled_dot_product_attention(q.float(), k.float(), v.float(), is_causal=True)).abs().max().item()
    assert err < 3e-2, err
    return f"maxerr {err:.2g}"
check("SDPA (AOTriton)", sdpa)

def conv():
    x = torch.randn(8, 64, 56, 56, device="cuda"); w = torch.randn(128, 64, 3, 3, device="cuda")
    err = rel(F.conv2d(x, w, padding=1).cpu(), F.conv2d(x.cpu().double(), w.cpu().double(), padding=1))
    assert err < 1e-3, err
    return f"relerr {err:.2g}"
check("conv2d (MIOpen, untuned)", conv)

def triton_add():
    import triton, triton.language as tl
    @triton.jit
    def k_add(a, b, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK); m = i < n
        tl.store(a + i, tl.load(a + i, mask=m) + tl.load(b + i, mask=m), mask=m)
    a = torch.randn(1 << 20, device="cuda"); b = torch.randn_like(a); c = a + b
    k_add[(1024,)](a, b, a.numel(), BLOCK=1024)
    assert torch.allclose(a, c)
    return f"triton {triton.__version__}"
check("Triton kernel", triton_add)

def flydsl_vecadd():
    import flydsl, flydsl.compiler as flyc, flydsl.expr as fx

    @flyc.kernel  # FlyDSL's README vector add, kept in its plain form for the tracer
    def vec_add_kernel(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, block_dim: fx.Constexpr[int]):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        tA = fx.slice(fx.logical_divide(A, fx.make_layout(block_dim, 1)), (None, bid))
        tB = fx.slice(fx.logical_divide(B, fx.make_layout(block_dim, 1)), (None, bid))
        tC = fx.slice(fx.logical_divide(C, fx.make_layout(block_dim, 1)), (None, bid))
        tA = fx.logical_divide(tA, fx.make_layout(1, 1))
        tB = fx.logical_divide(tB, fx.make_layout(1, 1))
        tC = fx.logical_divide(tC, fx.make_layout(1, 1))
        atom = fx.make_copy_atom(fx.UniversalCopy32b(), fx.Float32)
        rA = fx.make_rmem_tensor(1, fx.Float32)
        rB = fx.make_rmem_tensor(1, fx.Float32)
        rC = fx.make_rmem_tensor(1, fx.Float32)
        fx.copy_atom_call(atom, fx.slice(tA, (None, tid)), rA)
        fx.copy_atom_call(atom, fx.slice(tB, (None, tid)), rB)
        vC = fx.arith.addf(fx.memref_load_vec(rA), fx.memref_load_vec(rB))
        fx.memref_store_vec(vC, rC)
        fx.copy_atom_call(atom, rC, fx.slice(tC, (None, tid)))

    @flyc.jit
    def vec_add(A: fx.Tensor, B: fx.Tensor, C: fx.Tensor, n: fx.Int32, const_n: fx.Constexpr[int],
                stream: fx.Stream = fx.Stream(None)):
        vec_add_kernel(A, B, C, 64).launch(grid=((n + 63) // 64, 1, 1), block=[64, 1, 1], stream=stream)

    n = 4096
    A, B = torch.randn(n, device="cuda"), torch.randn(n, device="cuda"); C = torch.zeros(n, device="cuda")
    vec_add(A, B, C, n, n + 1, stream=torch.cuda.Stream()); torch.cuda.synchronize()
    assert torch.allclose(C, A + B)
    return f"flydsl {flydsl.__version__}"
check("FlyDSL kernel", flydsl_vecadd)

def aiter_rmsnorm():
    import aiter
    x = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16); w = torch.randn(4096, device="cuda", dtype=torch.bfloat16)
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()
    err = (aiter.rms_norm(x, w, 1e-6).float() - ref).abs().max().item(); assert err < 0.1, err
    return f"maxerr {err:.2g}"
check("AITER rms_norm", aiter_rmsnorm)

def aiter_layernorm():  # AITER on FlyDSL: compiles through AITER's launcher and kernel cache
    import sys, aiter
    x = torch.randn(256, 4096, device="cuda", dtype=torch.bfloat16)
    w, b = (torch.randn(4096, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    ref = F.layer_norm(x.float(), (4096,), w.float(), b.float(), 1e-5)
    err = (aiter.layer_norm(x, w, b, 1e-5).float() - ref).abs().max().item(); assert err < 0.1, err
    assert "aiter.ops.flydsl.layernorm" in sys.modules, "not served by FlyDSL"
    return f"maxerr {err:.2g}"
check("AITER layer_norm (FlyDSL)", aiter_layernorm)

def aiter_fa():  # CK module: loads through the torch-ABI shim
    import aiter
    q, k, v = (torch.randn(2, 1024, 16, 128, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    o = aiter.flash_attn_func(q, k, v, causal=True); o = o[0] if isinstance(o, tuple) else o
    ref = F.scaled_dot_product_attention(*(t.transpose(1, 2).float() for t in (q, k, v)), is_causal=True).transpose(1, 2)
    err = (o.float() - ref).abs().max().item(); assert err < 3e-2, err
    return f"maxerr {err:.2g}"
check("AITER flash_attn_func (CK)", aiter_fa)

def aiter_gemm_a8w8():  # CK module: loads through the torch-ABI shim
    import aiter
    x = torch.randint(-20, 20, (128, 4096), device="cuda", dtype=torch.int8)
    w = torch.randint(-20, 20, (4096, 4096), device="cuda", dtype=torch.int8)
    xs = torch.rand(128, 1, device="cuda"); ws = torch.rand(1, 4096, device="cuda")
    err = rel(aiter.gemm_a8w8_CK(x, w, xs, ws, dtype=torch.bfloat16), (x.float() @ w.float().T) * xs * ws)
    assert err < 1e-2, err
    return f"relerr {err:.2g}"
check("AITER gemm_a8w8_CK", aiter_gemm_a8w8)

def tilelang_import():
    import tilelang
    return f"tilelang {tilelang.__version__}"
check("TileLang import", tilelang_import)
PY
python checks.py > checks.log 2>&1
grep -E '^\[(ok|FAIL|info)\]' checks.log
fails=$((fails + $(grep -c '^\[FAIL\]' checks.log)))
grep -q '^\[info\] torch' checks.log || { tail -20 checks.log; fail "python checks did not run"; }
python -m pip check >/dev/null 2>&1 && pass "pip check" || fail "pip check"

((fails == 0)) && echo "smoke: all checks passed" || echo "smoke: $fails check(s) FAILED"
exit $((fails > 0))
