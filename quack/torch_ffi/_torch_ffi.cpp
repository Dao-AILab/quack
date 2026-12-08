// Copyright (c) 2026, QuACK team.
// Generic C++ TORCH_LIBRARY -> Apache TVM-FFI dispatch bridge.
//
// Exposes two generic C++ operators sharing one lock-free launcher:
//   quack_c::run_tvm_ffi_flat(...)  — flat optional fast path (StableIValue, zero list alloc)
//   quack_c::run_tvm_ffi(...)       — variadic Tensor[]/float[]/int[] overflow path
//
// Design invariants:
//   1. Lock-free hot path: plans are published into a fixed-capacity atomic
//      pointer table with release/acquire semantics. Plan IDs are strictly
//      monotonic and never reused; plans are freed only at process exit via
//      atexit after invalidating g_process_nonce.
//   2. Cross-process cache safety: every call checks `nonce == g_process_nonce`
//      BEFORE any empty-output fast exit, preventing Inductor FX disk cache hits
//      from silently naming the wrong kernel across processes.
//   3. Zero-alloc flat dispatch: top-level tensors cross as borrowed stack
//      DLTensor* (AnyView); constant tuples are pre-built once into
//      LaunchPlan::static_arrays; dynamic tuples (containing runtime tensors or
//      scalars) allocate only when present via tvm::ffi::Any dyn_owners[].
//      Misaligned read inputs are cloned to a fresh 256B-aligned buffer only on
//      the misaligned slow path.
//   4. Multi-device & stream safety: activates c10::cuda::CUDAGuard(dev_id) and
//      binds c10::cuda::getCurrentCUDAStream(dev_id) via RAII TVMFFIEnvSetStream.
//   5. Autograd safety: mutated outputs bump TensorImpl version counters so
//      autograd detects any in-place overwrite of saved tensors.

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <tvm/ffi/any.h>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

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
#include <tuple>
#include <vector>

namespace quack_torch_ffi {
namespace {

constexpr size_t kMaxPlans = 16384;
constexpr size_t kMaxTensors = 32;
constexpr size_t kMaxArgs = 32;

// ArgKind encoding shared with quack/torch_ffi/__init__.py
enum ArgKind : int32_t {
  kNone = 0,
  kTensorIn = 1,     // ins[idx], aux = req_align (bytes)
  kTensorOut = 2,    // outs[idx], aux = req_align (bytes)
  kFloatScalar = 3,  // f_scalars[idx]
  kIntScalar = 4,    // i_scalars[idx]
  kConstFloat = 5,   // bit-cast double from const_bits
  kConstInt = 6,     // int64 from const_bits
  kConstBool = 7,    // bool from const_bits != 0
  kTuple = 8,        // registration input: tuple_children[idx .. idx+aux)
  // Internal resolved tuple kinds (set at registration):
  kStaticTuple = 9,   // plan.static_arrays[idx] (pre-built, zero alloc)
  kDynamicTuple = 10, // plan.tuple_children[idx .. idx+aux) -> runtime Array
};

using NodeTuple = std::tuple<int32_t, int32_t, int32_t, int64_t>;

struct ArgNode {
  int32_t kind;
  int32_t idx;
  int32_t aux;
  int64_t const_bits;
};

struct LaunchPlan {
  tvm::ffi::Function func{nullptr};
  std::vector<ArgNode> nodes;
  std::vector<ArgNode> tuple_children;
  std::vector<tvm::ffi::Array<tvm::ffi::Any>> static_arrays;
};

// Zero-copy owning NDAllocator for tensors placed inside kDynamicTuple Arrays.
// Retains an at::Tensor refcount so storage stays alive for the lifetime of the
// tvm::ffi::Tensor without copying device memory.
struct AtTensorNDAlloc {
  at::Tensor keep;
  void AllocData(DLTensor* t) const { t->data = keep.data_ptr(); }
  void FreeData(DLTensor*) const {}
};

inline tvm::ffi::Tensor make_owned_tvm_tensor(const at::Tensor& t, const DLTensor& dl) {
  return tvm::ffi::Tensor::FromNDAllocStrided(
      AtTensorNDAlloc{t},
      tvm::ffi::ShapeView(dl.shape, dl.ndim),
      tvm::ffi::ShapeView(dl.strides, dl.ndim),
      dl.dtype,
      dl.device);
}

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
  g_process_nonce.store(0, std::memory_order_seq_cst);
  {
    py::gil_scoped_release release;
    while (g_active_calls.load(std::memory_order_seq_cst) > 0) {
      std::this_thread::yield();
    }
  }
  std::lock_guard<std::mutex> lk(g_plan_mu);
  size_t n = g_num_plans.load(std::memory_order_acquire);
  for (size_t i = 0; i < n; ++i) {
    g_plans[i].store(nullptr, std::memory_order_release);
  }
  plan_storage().clear();
}

inline DLDataType scalar_type_to_dl(at::ScalarType st) {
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

  inline int32_t init(const at::Tensor& t) {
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
    dl.dtype = scalar_type_to_dl(t.scalar_type());
    dl.shape = shape;
    dl.strides = strides;
    dl.byte_offset = 0;
    return dev_id;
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
  inline ActiveCallGuard() { g_active_calls.fetch_add(1, std::memory_order_seq_cst); }
  inline ~ActiveCallGuard() { g_active_calls.fetch_sub(1, std::memory_order_seq_cst); }
};

inline bool is_const_kind(int32_t kind) {
  return kind == kNone || kind == kConstFloat || kind == kConstInt || kind == kConstBool;
}

inline double bits_to_double(int64_t bits) {
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(double));
  return v;
}

inline tvm::ffi::Any const_node_to_any(const ArgNode& node) {
  switch (node.kind) {
    case kNone:       return tvm::ffi::Any(nullptr);
    case kConstFloat: return tvm::ffi::Any(bits_to_double(node.const_bits));
    case kConstInt:   return tvm::ffi::Any(node.const_bits);
    case kConstBool:  return tvm::ffi::Any(node.const_bits != 0);
    default:
      TORCH_CHECK(false, "quack_c: non-const ArgKind in static tuple: ", node.kind);
  }
}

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

inline bool is_safe_strided_copy(const at::Tensor& t) {
  if (t.is_contiguous()) return true;
  if (t.dim() == 2) {
    return (t.stride(0) == 1 && t.stride(1) >= t.size(0)) ||
           (t.stride(1) == 1 && t.stride(0) >= t.size(1));
  }
  if (t.dim() == 3) {
    return (t.stride(2) == 1 && t.stride(1) >= t.size(2) &&
            t.stride(0) >= t.size(1) * t.stride(1)) ||
           (t.stride(1) == 1 && t.stride(2) >= t.size(1) &&
            t.stride(0) >= t.size(2) * t.stride(2));
  }
  return false;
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
  StackDLTensor dls[kMaxTensors];
  tvm::ffi::AnyView args[kMaxArgs];
  at::Tensor aligned_copies[kMaxTensors];
  // Default-constructed Any is None (zero heap allocation on flat launches).
  tvm::ffi::Any dyn_owners[kMaxArgs];
  size_t copy_idx = 0;
  size_t dl_idx = 0;
  size_t dyn_idx = 0;
  int32_t dev_id = -1;

  auto prepare_tensor = [&](bool is_out, int32_t idx, int32_t req_align,
                            const at::Tensor*& out_ref) -> DLTensor* {
    const at::Tensor* tp = nullptr;
    if (is_out) {
      TORCH_CHECK(static_cast<size_t>(idx) < n_outs, "quack_c: outs index OOB");
      tp = out_ptrs[idx];
      TORCH_CHECK(tp != nullptr && tp->defined(), "quack_c: null tensor in outs[", idx, "]");
    } else {
      TORCH_CHECK(static_cast<size_t>(idx) < n_ins, "quack_c: ins index OOB");
      tp = in_ptrs[idx];
      TORCH_CHECK(tp != nullptr && tp->defined(), "quack_c: null tensor in ins[", idx, "]");
    }
    TORCH_CHECK(dl_idx < kMaxTensors, "quack_c: too many tensors");
    if (req_align > 1 &&
        (reinterpret_cast<uintptr_t>(tp->data_ptr()) % static_cast<uintptr_t>(req_align)) != 0) {
      TORCH_CHECK(
          !is_out,
          "quack_c: misaligned output tensor at outs[",
          idx,
          "] (required ",
          req_align,
          "-byte alignment)");
      // Normal CUDA allocations are 256B-aligned (fast path); for rare misaligned
      // read slices, copy into a fresh aligned buffer preserving strides.
      if (tp->is_contiguous()) {
        aligned_copies[copy_idx] = tp->clone(at::MemoryFormat::Contiguous);
      } else if (is_safe_strided_copy(*tp)) {
        at::Tensor fresh = at::empty_strided(tp->sizes(), tp->strides(), tp->options());
        fresh.copy_(*tp);
        aligned_copies[copy_idx] = std::move(fresh);
      } else {
        TORCH_CHECK(
            false,
            "quack_c: misaligned non-contiguous input tensor at ins[",
            idx,
            "] (required ",
            req_align,
            "-byte alignment)");
      }
      tp = &aligned_copies[copy_idx++];
    }
    int32_t d = dls[dl_idx].init(*tp);
    if (dev_id < 0) {
      dev_id = d;
    } else {
      TORCH_CHECK(dev_id == d, "quack_c: mixed CUDA devices in single call");
    }
    out_ref = tp;
    return &dls[dl_idx++].dl;
  };

  auto decode_pod = [&](const ArgNode& node, auto& dst) {
    switch (node.kind) {
      case kNone:
        dst = nullptr;
        break;
      case kFloatScalar:
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_f, "quack_c: f_scalars index OOB");
        dst = f_scalars[node.idx];
        break;
      case kIntScalar:
        TORCH_CHECK(static_cast<size_t>(node.idx) < n_i, "quack_c: i_scalars index OOB");
        dst = i_scalars[node.idx];
        break;
      case kConstFloat:
        dst = bits_to_double(node.const_bits);
        break;
      case kConstInt:
        dst = node.const_bits;
        break;
      case kConstBool:
        dst = (node.const_bits != 0);
        break;
      case kStaticTuple:
        dst = plan->static_arrays[node.idx];
        break;
      default:
        TORCH_CHECK(false, "quack_c: unexpected ArgKind ", node.kind);
    }
  };

  for (size_t i = 0; i < num_args; ++i) {
    const ArgNode& node = plan->nodes[i];
    if (node.kind == kTensorIn || node.kind == kTensorOut) {
      const at::Tensor* ref = nullptr;
      args[i] = prepare_tensor(node.kind == kTensorOut, node.idx, node.aux, ref);
    } else if (node.kind == kDynamicTuple) {
      const size_t start = static_cast<size_t>(node.idx);
      const size_t cnt = static_cast<size_t>(node.aux);
      tvm::ffi::Any elems[kMaxArgs];
      for (size_t c = 0; c < cnt; ++c) {
        const ArgNode& cn = plan->tuple_children[start + c];
        if (cn.kind == kTensorIn || cn.kind == kTensorOut) {
          const at::Tensor* ref = nullptr;
          DLTensor* dlp = prepare_tensor(cn.kind == kTensorOut, cn.idx, cn.aux, ref);
          elems[c] = make_owned_tvm_tensor(*ref, *dlp);
        } else {
          decode_pod(cn, elems[c]);
        }
      }
      auto arr = tvm::ffi::Array<tvm::ffi::Any>(elems, elems + cnt);
      args[i] = arr;
      dyn_owners[dyn_idx++] = std::move(arr);
    } else {
      decode_pod(node, args[i]);
    }
  }

  TORCH_CHECK(dev_id >= 0, "quack_c: plan call had no CUDA tensors");
  c10::cuda::CUDAGuard device_guard(static_cast<c10::DeviceIndex>(dev_id));
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream(dev_id).stream();
  StreamGuard sg(dev_id, stream);
  tvm::ffi::Any rv;
  try {
    plan->func.CallPacked(tvm::ffi::PackedArgs(args, static_cast<int32_t>(num_args)), &rv);
  } catch (const tvm::ffi::Error& e) {
    TORCH_CHECK(false, "quack_c: TVMFFIFunctionCall failed | ", e.what());
  }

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

int64_t get_process_nonce() { return g_process_nonce.load(std::memory_order_acquire); }

void validate_leaf_node(const ArgNode& node) {
  switch (node.kind) {
    case kNone:
    case kConstFloat:
    case kConstInt:
    case kConstBool:
      return;
    case kTensorIn:
    case kTensorOut:
      TORCH_CHECK(node.idx >= 0, "quack_c: negative tensor idx");
      TORCH_CHECK(node.aux >= 0 && node.aux <= 128, "quack_c: invalid req_align ", node.aux);
      return;
    case kFloatScalar:
    case kIntScalar:
      TORCH_CHECK(node.idx >= 0, "quack_c: negative scalar idx");
      return;
    default:
      TORCH_CHECK(false, "quack_c: invalid ArgKind ", node.kind);
  }
}

int64_t register_plan_from_handle(
    uint64_t chandle,
    const std::vector<NodeTuple>& raw_nodes,
    const std::vector<NodeTuple>& raw_children) {
  TORCH_CHECK(chandle != 0, "quack_c: null TVM-FFI function handle");
  TORCH_CHECK(raw_nodes.size() <= kMaxArgs, "quack_c: recipe exceeds kMaxArgs");

  auto* obj = reinterpret_cast<TVMFFIObject*>(static_cast<uintptr_t>(chandle));
  TVMFFIAny func_any{};
  func_any.type_index = obj->type_index;
  func_any.v_obj = obj;
  tvm::ffi::Function func =
      tvm::ffi::AnyView::CopyFromTVMFFIAny(func_any).cast<tvm::ffi::Function>();

  auto plan = std::make_unique<LaunchPlan>();
  plan->func = std::move(func);

  plan->tuple_children.reserve(raw_children.size());
  for (const auto& t : raw_children) {
    ArgNode cn{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)};
    validate_leaf_node(cn);
    plan->tuple_children.push_back(cn);
  }

  plan->nodes.reserve(raw_nodes.size());
  for (const auto& t : raw_nodes) {
    ArgNode node{std::get<0>(t), std::get<1>(t), std::get<2>(t), std::get<3>(t)};
    if (node.kind == kTuple) {
      TORCH_CHECK(node.idx >= 0 && node.aux >= 0, "quack_c: negative tuple slice");
      const size_t start = static_cast<size_t>(node.idx);
      const size_t cnt = static_cast<size_t>(node.aux);
      TORCH_CHECK(cnt <= kMaxArgs, "quack_c: tuple length exceeds kMaxArgs");
      TORCH_CHECK(
          start <= plan->tuple_children.size() && cnt <= plan->tuple_children.size() - start,
          "quack_c: tuple_children OOB");
      bool all_const = true;
      for (size_t c = 0; c < cnt; ++c) {
        if (!is_const_kind(plan->tuple_children[start + c].kind)) {
          all_const = false;
          break;
        }
      }
      if (all_const) {
        tvm::ffi::Any elems[kMaxArgs];
        for (size_t c = 0; c < cnt; ++c) {
          elems[c] = const_node_to_any(plan->tuple_children[start + c]);
        }
        int32_t arr_idx = static_cast<int32_t>(plan->static_arrays.size());
        plan->static_arrays.emplace_back(elems, elems + cnt);
        node = ArgNode{kStaticTuple, arr_idx, 0, 0};
      } else {
        node.kind = kDynamicTuple;
      }
    } else {
      validate_leaf_node(node);
    }
    plan->nodes.push_back(node);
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
  m.def("register_plan_from_handle", &quack_torch_ffi::register_plan_from_handle);
  m.def("_shutdown_plans_at_exit", &quack_torch_ffi::shutdown_plans_at_exit);
}
