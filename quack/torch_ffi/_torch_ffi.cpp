// Copyright (c) 2026, QuACK team.
// Generic single-op C++ TORCH_LIBRARY -> Apache TVM-FFI dispatch bridge.
//
// Exposes ONE generic C++ operator:
//   quack_c::run_tvm_ffi(int plan_id, int nonce, Tensor[] ins, Tensor(a!)[] outs,
//                        float[] f_scalars, int[] i_scalars) -> ()
//
// Works on PyTorch 2.x for default torch.compile (Python wrapper) and on
// PyTorch >= 2.14 for zero-Python/zero-GIL torch.compile(cpp_wrapper=True)
// (PR #184099 boxed list dispatch + PR #190551 single-element Tensor[] fix).
//
// Design invariants:
//   1. Lock-free hot path: plans are published into a fixed-capacity atomic
//      pointer table with release/acquire semantics. Plan IDs are strictly
//      monotonic and never reused; plans are freed only at process exit via
//      atexit after invalidating g_process_nonce.
//   2. Cross-process cache safety: every call checks `nonce == g_process_nonce`
//      BEFORE any empty-output fast exit, preventing Inductor FX disk cache hits
//      from silently naming the wrong kernel across processes.
//   3. Zero-alloc flat dispatch: tensors cross as borrowed stack DLTensor*
//      (kTVMFFIDLTensorPtr); static CuTe-DSL TupleParams (e.g. EpilogueArguments,
//      TileSchedulerOptions) are pre-built once into LaunchPlan::static_arrays.
//      Misaligned inputs (incl. contiguous buf[1:].view(M, N)) are cloned to a
//      fresh 256B-aligned buffer in C++ only on the misaligned slow path.
//   4. Multi-device & stream safety: activates c10::cuda::CUDAGuard(dev_id),
//      binds c10::cuda::getCurrentCUDAStream(dev_id) via RAII TVMFFIEnvSetStream,
//      and always restores previous device/stream + releases any owned return
//      object on exit or error.
//   5. Autograd safety: mutated outputs bump TensorImpl version counters so
//      autograd detects any in-place overwrite of saved tensors.
//   6. Local-memory ops only: distributed NVLS / symm_mem sidecars require an
//      explicit ordered effect boundary (EffectType.ORDERED) and must not rely
//      on Tensor(a!) functionalization alone.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/c_env_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace quack_torch_ffi {
namespace {

constexpr size_t kMaxPlans = 16384;
constexpr size_t kMaxTensors = 32;
constexpr size_t kMaxArgs = 32;

// ArgKind encoding shared with quack/torch_ffi/__init__.py
enum ArgKind : int32_t {
  kNone = 0,
  kTensorIn = 1,     // ins[idx], aux low byte = dtype_override, bits [8..15] = req_align
  kTensorOut = 2,    // outs[idx], aux low byte = dtype_override
  kFloatScalar = 3,  // f_scalars[idx]
  kIntScalar = 4,    // i_scalars[idx]
  kConstFloat = 5,   // bit-cast double from const_bits
  kConstInt = 6,     // int64 from const_bits
  kStaticTuple = 7,  // plan.static_arrays[idx] (pre-built kTVMFFIArray)
};

// DLDataType overrides for dtypes that cross custom_op boundaries as raw uint8
enum DtypeOverride : int32_t {
  kDtypeNone = 0,
  kDtypeFloat8E8M0 = 1,    // DLDataType{14, 8, 1}
  kDtypeFloat4E2M1x2 = 2,  // DLDataType{17, 4, 2} (physical packed sizes/strides)
};

// Static tuple element tags for build-time array construction
enum ConstElemKind : int32_t {
  kElemNone = 0,
  kElemInt = 1,
  kElemFloat = 2,
  kElemBool = 3,
};

struct ArgNode {
  int32_t kind;
  int32_t idx;
  int32_t aux;
  int64_t const_bits;
};

struct LaunchPlan {
  TVMFFIObjectHandle func = nullptr;
  std::vector<ArgNode> nodes;
  std::vector<tvm::ffi::Array<tvm::ffi::Any>> static_arrays;

  ~LaunchPlan() {
    if (func != nullptr) {
      TVMFFIObjectDecRef(func);
      func = nullptr;
    }
  }
};

int64_t init_process_nonce() {
  std::random_device rd;
  uint64_t hi = static_cast<uint64_t>(rd());
  uint64_t lo = static_cast<uint64_t>(rd());
  int64_t val = static_cast<int64_t>((hi << 32) ^ lo);
  return (val == 0) ? 1 : val;
}

std::atomic<int64_t> g_process_nonce{init_process_nonce()};
// In-flight GIL-free reader counter paired with g_process_nonce (Dekker seq_cst)
// so atexit shutdown quiesces all active calls before freeing LaunchPlans.
std::atomic<int64_t> g_active_calls{0};

std::mutex g_plan_mu;
std::array<std::atomic<LaunchPlan*>, kMaxPlans> g_plans{};
std::atomic<size_t> g_num_plans{0};

// Immortal heap storage: avoids C++ static destructors running after Py_FinalizeEx.
std::vector<std::unique_ptr<LaunchPlan>>& plan_storage() {
  static auto* storage = new std::vector<std::unique_ptr<LaunchPlan>>();
  return *storage;
}

// Called exclusively from Python atexit while the interpreter is still alive.
void shutdown_plans_at_exit() {
  // 1. Invalidate nonce (seq_cst) so no new callers can enter after this point.
  g_process_nonce.store(0, std::memory_order_seq_cst);
  // 2. Release the GIL while quiescing in-flight callers so any Python-backed
  //    TVM-FFI function that needs the GIL can finish and decrement g_active_calls.
  {
    py::gil_scoped_release release;
    while (g_active_calls.load(std::memory_order_seq_cst) > 0) {
      std::this_thread::yield();
    }
  }
  // 3. Destroy plans with the GIL reacquired (safe for TVMFFIPyObjectDeleter).
  std::lock_guard<std::mutex> lk(g_plan_mu);
  size_t n = g_num_plans.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    g_plans[i].store(nullptr, std::memory_order_release);
  }
  plan_storage().clear();
}

inline DLDataType scalar_type_to_dl(at::ScalarType st, int32_t dtype_override) {
  if (dtype_override != kDtypeNone) {
    if (dtype_override == kDtypeFloat8E8M0) {
      TORCH_CHECK(
          st == at::kByte || st == at::kFloat8_e8m0fnu,
          "quack_c: kDtypeFloat8E8M0 override requires uint8 or float8_e8m0fnu storage, got ",
          st);
      return DLDataType{14, 8, 1};
    }
    if (dtype_override == kDtypeFloat4E2M1x2) {
      TORCH_CHECK(
          st == at::kByte || st == at::kFloat4_e2m1fn_x2,
          "quack_c: kDtypeFloat4E2M1x2 override requires uint8 or float4_e2m1fn_x2 storage, got ",
          st);
      return DLDataType{17, 4, 2};
    }
    TORCH_CHECK(false, "quack_c: unknown dtype_override tag ", dtype_override);
  }
  switch (st) {
    case at::kFloat:            return DLDataType{kDLFloat, 32, 1};
    case at::kHalf:             return DLDataType{kDLFloat, 16, 1};
    case at::kBFloat16:         return DLDataType{kDLBfloat, 16, 1};
    case at::kDouble:           return DLDataType{kDLFloat, 64, 1};
    case at::kChar:             return DLDataType{kDLInt, 8, 1};
    case at::kShort:            return DLDataType{kDLInt, 16, 1};
    case at::kInt:              return DLDataType{kDLInt, 32, 1};
    case at::kLong:             return DLDataType{kDLInt, 64, 1};
    case at::kByte:             return DLDataType{kDLUInt, 8, 1};
    case at::kBool:             return DLDataType{kDLBool, 8, 1};
    case at::kFloat8_e4m3fn:    return DLDataType{10, 8, 1};
    case at::kFloat8_e5m2:      return DLDataType{12, 8, 1};
    case at::kFloat8_e8m0fnu:   return DLDataType{14, 8, 1};
    case at::kFloat4_e2m1fn_x2: return DLDataType{17, 4, 2};
    default:
      TORCH_CHECK(false, "quack_c: unsupported ScalarType for TVM-FFI DLTensor: ", st);
  }
}

struct StackDLTensor {
  DLTensor dl;
  int64_t shape[8];
  int64_t strides[8];

  inline int32_t init(const at::Tensor& t, int32_t dtype_override = kDtypeNone) {
    TORCH_CHECK(t.is_cuda(), "quack_c: expected CUDA tensor");
    int ndim = static_cast<int>(t.dim());
    TORCH_CHECK(ndim >= 0 && ndim <= 8, "quack_c: tensor ndim > 8");
    auto sz = t.sizes();
    auto st = t.strides();
    for (int i = 0; i < ndim; ++i) {
      shape[i] = sz[i];
      strides[i] = st[i];
    }
    int32_t dev_id = static_cast<int32_t>(t.get_device());
    dl.data = t.data_ptr();
    dl.device = DLDevice{kDLCUDA, dev_id};
    dl.ndim = ndim;
    dl.dtype = scalar_type_to_dl(t.scalar_type(), dtype_override);
    dl.shape = shape;
    dl.strides = strides;
    dl.byte_offset = 0;
    return dev_id;
  }
};

inline TVMFFIAny make_none_any() {
  TVMFFIAny a{};
  a.type_index = kTVMFFINone;
  return a;
}
inline TVMFFIAny make_int_any(int64_t v) {
  TVMFFIAny a{};
  a.type_index = kTVMFFIInt;
  a.v_int64 = v;
  return a;
}
inline TVMFFIAny make_float_any(double v) {
  TVMFFIAny a{};
  a.type_index = kTVMFFIFloat;
  a.v_float64 = v;
  return a;
}
inline TVMFFIAny make_dltensor_any(DLTensor* ptr) {
  TVMFFIAny a{};
  a.type_index = kTVMFFIDLTensorPtr;
  a.v_ptr = ptr;
  return a;
}

struct OwnedAnyGuard {
  TVMFFIAny val = make_none_any();
  ~OwnedAnyGuard() {
    if (val.type_index >= kTVMFFIStaticObjectBegin && val.v_obj != nullptr) {
      TVMFFIObjectDecRef(val.v_obj);
      val.v_obj = nullptr;
    }
  }
};

struct StreamGuard {
  int32_t dev;
  TVMFFIStreamHandle prev = nullptr;
  bool active = false;

  inline StreamGuard(int32_t device_id, cudaStream_t s) : dev(device_id) {
    int rc = TVMFFIEnvSetStream(kDLCUDA, dev, static_cast<TVMFFIStreamHandle>(s), &prev);
    TORCH_CHECK(rc == 0, "quack_c: TVMFFIEnvSetStream failed with code ", rc);
    active = true;
  }
  inline ~StreamGuard() {
    if (active) {
      TVMFFIEnvSetStream(kDLCUDA, dev, prev, nullptr);
    }
  }
};

struct ActiveCallGuard {
  inline ActiveCallGuard() {
    g_active_calls.fetch_add(1, std::memory_order_seq_cst);
  }
  inline ~ActiveCallGuard() {
    g_active_calls.fetch_sub(1, std::memory_order_seq_cst);
  }
};

inline const LaunchPlan* lookup_plan(int64_t plan_id, int64_t nonce) {
  int64_t expected = g_process_nonce.load(std::memory_order_seq_cst);
  TORCH_CHECK(
      expected != 0 && nonce == expected,
      "quack_c: stale cross-process plan_id (nonce mismatch: got ",
      nonce,
      ", expected ",
      expected,
      "); clear stale Inductor cache or re-trace.");
  size_t n = g_num_plans.load(std::memory_order_acquire);
  TORCH_CHECK(
      plan_id >= 0 && static_cast<size_t>(plan_id) < n,
      "quack_c: invalid plan_id ",
      plan_id,
      " (registered=",
      n,
      ")");
  LaunchPlan* plan = g_plans[static_cast<size_t>(plan_id)].load(std::memory_order_acquire);
  TORCH_CHECK(plan != nullptr && plan->func != nullptr, "quack_c: null plan ", plan_id);
  return plan;
}

inline void invoke_tvm_ffi_checked(
    TVMFFIObjectHandle func,
    TVMFFIAny* args,
    int32_t num_args,
    int32_t dev_id) {
  c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_id).stream();
  StreamGuard sg(dev_id, stream);
  OwnedAnyGuard result_guard;
  int err = TVMFFIFunctionCall(func, args, num_args, &result_guard.val);
  if (err != 0) {
    TVMFFIObjectHandle err_obj = nullptr;
    TVMFFIErrorMoveFromRaised(&err_obj);
    std::string msg = "quack_c: TVMFFIFunctionCall failed (code " + std::to_string(err) + ")";
    if (err_obj != nullptr) {
      auto* cell = reinterpret_cast<TVMFFIErrorCell*>(
          reinterpret_cast<char*>(err_obj) + sizeof(TVMFFIObject));
      msg += " | ";
      msg.append(cell->kind.data, cell->kind.size);
      msg += ": ";
      msg.append(cell->message.data, cell->message.size);
      TVMFFIObjectDecRef(err_obj);
    }
    TORCH_CHECK(false, msg);
  }
}

void dispatch_plan_raw(
    const LaunchPlan* plan,
    const at::Tensor* const* in_ptrs,
    size_t n_ins,
    at::Tensor* const* out_ptrs,
    size_t n_outs,
    const double* f_scalars,
    size_t n_f,
    const int64_t* i_scalars,
    size_t n_i) {
  // Skip launching a 0-work kernel iff at least one defined output exists and
  // EVERY defined output has 0 elements (sound for all kernels writing only outs).
  bool has_defined_out = false;
  bool all_outs_empty = true;
  for (size_t i = 0; i < n_outs; ++i) {
    if (out_ptrs[i] != nullptr && out_ptrs[i]->defined()) {
      has_defined_out = true;
      if (out_ptrs[i]->numel() > 0) {
        all_outs_empty = false;
        break;
      }
    }
  }
  if (has_defined_out && all_outs_empty) {
    return;
  }

  const size_t num_args = plan->nodes.size();
  TORCH_CHECK(num_args <= kMaxArgs, "quack_c: num_args exceeds kMaxArgs");

  StackDLTensor dls[kMaxTensors];
  TVMFFIAny args[kMaxArgs];
  at::Tensor aligned_copies[kMaxTensors];
  size_t copy_idx = 0;
  size_t dl_idx = 0;
  int32_t dev_id = -1;

  for (size_t i = 0; i < num_args; ++i) {
    const ArgNode& node = plan->nodes[i];
    switch (node.kind) {
      case kNone:
        args[i] = make_none_any();
        break;
      case kTensorIn: {
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_ins, "quack_c: ins index OOB");
        const at::Tensor* tp = in_ptrs[node.idx];
        TORCH_CHECK(tp != nullptr && tp->defined(), "quack_c: null tensor in ins[", node.idx, "]");
        TORCH_CHECK(dl_idx < kMaxTensors, "quack_c: too many tensors");
        int32_t dtype_ov = node.aux & 0xFF;
        int32_t req_align = (node.aux >> 8) & 0xFF;
        // Trace time chose the default vectorized `div` using shapes/strides only (no data_ptr).
        // Normal CUDA allocations are 256B-aligned (fast path); for rare misaligned read slices,
        // copy into a fresh aligned buffer with identical strides rather than narrowing vecsize.
        if (req_align > 1 &&
            (reinterpret_cast<uintptr_t>(tp->data_ptr()) % static_cast<uintptr_t>(req_align)) !=
                0) {
          if (tp->is_contiguous()) {
            // Preserves exact row-major strides while allocating a fresh 256B-aligned buffer.
            aligned_copies[copy_idx] = tp->clone(at::MemoryFormat::Contiguous);
          } else if (
              (tp->dim() == 2 && tp->stride(0) == 1 && tp->stride(1) >= tp->size(0)) ||
              (tp->dim() == 2 && tp->stride(1) == 1 && tp->stride(0) >= tp->size(1)) ||
              (tp->dim() == 3 && tp->stride(2) == 1 && tp->stride(1) >= tp->size(2) &&
               tp->stride(0) >= tp->size(1) * tp->stride(1))) {
            // Non-overlapping column-major or padded row-major view: preserve exact strides
            // on a fresh 256B-aligned buffer.
            at::Tensor fresh = at::empty_strided(tp->sizes(), tp->strides(), tp->options());
            fresh.copy_(*tp);
            aligned_copies[copy_idx] = std::move(fresh);
          } else {
            TORCH_CHECK(
                false,
                "quack_c: misaligned non-contiguous input tensor at ins[",
                node.idx,
                "] (required ",
                req_align,
                "-byte alignment)");
          }
          tp = &aligned_copies[copy_idx];
          ++copy_idx;
        }
        int32_t d = dls[dl_idx].init(*tp, dtype_ov);
        if (dev_id < 0) {
          dev_id = d;
        } else {
          TORCH_CHECK(dev_id == d, "quack_c: mixed CUDA devices in single call");
        }
        args[i] = make_dltensor_any(&dls[dl_idx].dl);
        ++dl_idx;
        break;
      }
      case kTensorOut: {
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_outs, "quack_c: outs index OOB");
        at::Tensor* tp = out_ptrs[node.idx];
        TORCH_CHECK(tp != nullptr && tp->defined(), "quack_c: null tensor in outs[", node.idx, "]");
        TORCH_CHECK(dl_idx < kMaxTensors, "quack_c: too many tensors");
        int32_t dtype_ov = node.aux & 0xFF;
        int32_t req_align = (node.aux >> 8) & 0xFF;
        if (req_align > 1) {
          TORCH_CHECK(
              (reinterpret_cast<uintptr_t>(tp->data_ptr()) % static_cast<uintptr_t>(req_align)) ==
                  0,
              "quack_c: misaligned output tensor at outs[",
              node.idx,
              "] (required ",
              req_align,
              "-byte alignment)");
        }
        int32_t d = dls[dl_idx].init(*tp, dtype_ov);
        if (dev_id < 0) {
          dev_id = d;
        } else {
          TORCH_CHECK(dev_id == d, "quack_c: mixed CUDA devices in single call");
        }
        args[i] = make_dltensor_any(&dls[dl_idx].dl);
        ++dl_idx;
        break;
      }
      case kFloatScalar:
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_f, "quack_c: f_scalars index OOB");
        args[i] = make_float_any(f_scalars[node.idx]);
        break;
      case kIntScalar:
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_i, "quack_c: i_scalars index OOB");
        args[i] = make_int_any(i_scalars[node.idx]);
        break;
      case kConstFloat: {
        double v = 0.0;
        std::memcpy(&v, &node.const_bits, sizeof(double));
        args[i] = make_float_any(v);
        break;
      }
      case kConstInt:
        args[i] = make_int_any(node.const_bits);
        break;
      case kStaticTuple: {
        TORCH_CHECK(
            static_cast<size_t>(node.idx) < plan->static_arrays.size(),
            "quack_c: static_arrays index OOB");
        tvm::ffi::AnyView av(plan->static_arrays[node.idx]);
        args[i] = av.CopyToTVMFFIAny();
        break;
      }
      default:
        TORCH_CHECK(false, "quack_c: unknown ArgKind ", node.kind);
    }
  }

  TORCH_CHECK(dev_id >= 0, "quack_c: plan call had no CUDA tensors");
  invoke_tvm_ffi_checked(plan->func, args, static_cast<int32_t>(num_args), dev_id);

  for (size_t i = 0; i < n_outs; ++i) {
    if (out_ptrs[i] != nullptr && out_ptrs[i]->defined()) {
      out_ptrs[i]->unsafeGetTensorImpl()->bump_version();
    }
  }
}

void run_tvm_ffi_flat_cuda(
    int64_t plan_id,
    int64_t nonce,
    const std::optional<at::Tensor>& i0,
    const std::optional<at::Tensor>& i1,
    const std::optional<at::Tensor>& i2,
    const std::optional<at::Tensor>& i3,
    std::optional<at::Tensor> o0,
    std::optional<at::Tensor> o1,
    std::optional<at::Tensor> o2,
    std::optional<at::Tensor> o3,
    double f0,
    double f1,
    int64_t s0,
    int64_t s1) {
  ActiveCallGuard active_guard;
  const LaunchPlan* plan = lookup_plan(plan_id, nonce);
  const at::Tensor* in_ptrs[4] = {
      i0.has_value() ? &(*i0) : nullptr,
      i1.has_value() ? &(*i1) : nullptr,
      i2.has_value() ? &(*i2) : nullptr,
      i3.has_value() ? &(*i3) : nullptr,
  };
  at::Tensor* out_ptrs[4] = {
      o0.has_value() ? &(*o0) : nullptr,
      o1.has_value() ? &(*o1) : nullptr,
      o2.has_value() ? &(*o2) : nullptr,
      o3.has_value() ? &(*o3) : nullptr,
  };
  double f_scalars[2] = {f0, f1};
  int64_t i_scalars[2] = {s0, s1};
  dispatch_plan_raw(plan, in_ptrs, 4, out_ptrs, 4, f_scalars, 2, i_scalars, 2);
}

void run_tvm_ffi_cuda(
    int64_t plan_id,
    int64_t nonce,
    const std::vector<at::Tensor>& ins,
    std::vector<at::Tensor> outs,
    const std::vector<double>& f_scalars,
    const std::vector<int64_t>& i_scalars) {
  ActiveCallGuard active_guard;
  const LaunchPlan* plan = lookup_plan(plan_id, nonce);
  TORCH_CHECK(ins.size() <= kMaxTensors && outs.size() <= kMaxTensors, "quack_c: too many tensors");
  const at::Tensor* in_ptrs[kMaxTensors];
  at::Tensor* out_ptrs[kMaxTensors];
  for (size_t i = 0; i < ins.size(); ++i) in_ptrs[i] = &ins[i];
  for (size_t i = 0; i < outs.size(); ++i) out_ptrs[i] = &outs[i];
  dispatch_plan_raw(
      plan,
      in_ptrs,
      ins.size(),
      out_ptrs,
      outs.size(),
      f_scalars.data(),
      f_scalars.size(),
      i_scalars.data(),
      i_scalars.size());
}

int64_t get_process_nonce() {
  return g_process_nonce.load(std::memory_order_acquire);
}

int64_t register_plan_from_global(
    const std::string& global_name,
    const std::vector<int32_t>& kinds,
    const std::vector<int32_t>& idxs,
    const std::vector<int32_t>& auxs,
    const std::vector<int64_t>& const_bits,
    const std::vector<std::vector<int32_t>>& tuple_elem_kinds,
    const std::vector<std::vector<int64_t>>& tuple_elem_bits) {
  const size_t n = kinds.size();
  TORCH_CHECK(
      idxs.size() == n && auxs.size() == n && const_bits.size() == n, "recipe len mismatch");
  TORCH_CHECK(n <= kMaxArgs, "quack_c: recipe exceeds kMaxArgs");
  TORCH_CHECK(tuple_elem_kinds.size() == tuple_elem_bits.size(), "tuple spec len mismatch");

  TVMFFIByteArray ba{global_name.data(), global_name.size()};
  TVMFFIObjectHandle handle = nullptr;
  int err = TVMFFIFunctionGetGlobal(&ba, &handle);
  TORCH_CHECK(
      err == 0 && handle != nullptr, "quack_c: TVMFFIFunctionGetGlobal failed for ", global_name);

  auto plan = std::make_unique<LaunchPlan>();
  plan->func = handle;
  plan->nodes.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    plan->nodes.push_back(ArgNode{kinds[i], idxs[i], auxs[i], const_bits[i]});
  }

  plan->static_arrays.reserve(tuple_elem_kinds.size());
  for (size_t t = 0; t < tuple_elem_kinds.size(); ++t) {
    const auto& ek = tuple_elem_kinds[t];
    const auto& eb = tuple_elem_bits[t];
    TORCH_CHECK(ek.size() == eb.size(), "tuple element len mismatch");
    std::vector<tvm::ffi::Any> elems(ek.size());
    for (size_t j = 0; j < ek.size(); ++j) {
      switch (ek[j]) {
        case kElemNone:
          break;
        case kElemInt:
          elems[j] = eb[j];
          break;
        case kElemFloat: {
          double v = 0.0;
          std::memcpy(&v, &eb[j], sizeof(double));
          elems[j] = v;
          break;
        }
        case kElemBool:
          elems[j] = (eb[j] != 0);
          break;
        default:
          TORCH_CHECK(false, "quack_c: unknown ConstElemKind ", ek[j]);
      }
    }
    plan->static_arrays.emplace_back(elems.begin(), elems.end());
  }

  std::lock_guard<std::mutex> lk(g_plan_mu);
  TORCH_CHECK(g_process_nonce.load(std::memory_order_acquire) != 0, "quack_c: bridge shut down");
  size_t id = g_num_plans.load(std::memory_order_relaxed);
  TORCH_CHECK(id < kMaxPlans, "quack_c: exceeded kMaxPlans (", kMaxPlans, ")");
  LaunchPlan* raw = plan.get();
  plan_storage().push_back(std::move(plan));
  g_plans[id].store(raw, std::memory_order_release);
  g_num_plans.store(id + 1, std::memory_order_release);
  return static_cast<int64_t>(id);
}

}  // namespace
}  // namespace quack_torch_ffi

TORCH_LIBRARY(quack_c, m) {
  m.def(
      "run_tvm_ffi_flat(int plan_id, int nonce, "
      "Tensor? i0, Tensor? i1, Tensor? i2, Tensor? i3, "
      "Tensor(a0!)? o0, Tensor(a1!)? o1, Tensor(a2!)? o2, Tensor(a3!)? o3, "
      "float f0, float f1, int s0, int s1) -> ()");
  m.def(
      "run_tvm_ffi(int plan_id, int nonce, Tensor[] ins, Tensor(a!)[] outs, "
      "float[] f_scalars, int[] i_scalars) -> ()");
}

TORCH_LIBRARY_IMPL(quack_c, CUDA, m) {
  m.impl("run_tvm_ffi_flat", &quack_torch_ffi::run_tvm_ffi_flat_cuda);
  m.impl("run_tvm_ffi", &quack_torch_ffi::run_tvm_ffi_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("get_process_nonce", &quack_torch_ffi::get_process_nonce);
  m.def("register_plan_from_global", &quack_torch_ffi::register_plan_from_global);
  m.def("_shutdown_plans_at_exit", &quack_torch_ffi::shutdown_plans_at_exit);
}
