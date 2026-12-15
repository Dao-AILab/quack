// Copyright (c) 2026, QuACK team.
// Generic native runtime for quack ops: a cache of launch decisions made in Python.
//
// One kernel serves every registered op. Per call it
//   1. computes the op's KEY from the live arguments (see quack/dispatch/spec.py for
//      the encoding; quack.dispatch.key.KeyLayout.encode is the Python mirror),
//   2. looks the key up; on a hit it binds arguments and calls the recorded TVM-FFI
//      function, with no Python and no GIL,
//   3. on a miss calls Python once: resolve(key) returns the launch recipe, "nothing
//      to launch", or "this key is for the op's Python body".
// An op either mutates its outputs and returns nothing, or is functional: its recipe
// then declares each output's dtype and shape and the kernel allocates them per call.
// The graph only names the semantic op, so nothing process-local is baked into it.
//
// The key is everything a resolve function is allowed to see. A dim declared FREE is
// reduced to which other free dims it equals; a bucketed dim to its bucket; a stride to
// its power-of-two divisibility; a pointer to its alignment. Scalars declared PASS are
// absent from the key and can only be forwarded to the kernel.
//
// Built against PyTorch's stable ABI only: no ATen / c10 internals, no pybind11 and no
// Python.h. It compiles with a plain C++17 compiler in a few seconds, and Python talks
// to it through the C functions at the bottom (ctypes). What that implies:
//   * a kernel is a bare function pointer, so per-op state lives in a fixed table
//     reached through generated trampolines;
//   * arguments arrive untyped, so Python passes each op's argument kinds at registration;
//   * Python is reached through a C callback for misses (it only needs the key) and
//     through the dispatcher for the op's body (op "<name>__body", a Python kernel);
//   * a Python exception cannot cross the kernel boundary: Python stashes it, this file
//     throws std::runtime_error with its message, and the eager entry point re-raises
//     the original;
//   * there is no way to bump a tensor's version counter: eager callers do it in Python.
#define TORCH_TARGET_VERSION 0x020e000000000000ULL  // 2.14
#include <torch/csrc/stable/c/shim.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/stableivalue_conversions.h>
#include <torch/headeronly/core/ScalarType.h>

#include <tvm/ffi/any.h>
#include <tvm/ffi/c_api.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

namespace sd = torch::stable::detail;
using torch::headeronly::ScalarType;

constexpr size_t kMaxKey = 512;
constexpr size_t kMaxArgs = 32;
constexpr size_t kMaxSlots = 32;
constexpr size_t kMaxDyn = 16;       // distinct dynamic sizes in one key
constexpr size_t kMaxPolicies = 16;  // dim policy records per call
constexpr size_t kMaxPolicyInts = 128;     // ints in a call's dim policies
constexpr int64_t kMaxBins = 200;  // bin edges per dim policy (key.py: MAX_BINS)
constexpr int64_t kMaxRank = 8;
constexpr size_t kMaxOuts = 4;
constexpr size_t kMaxPool = 64;
constexpr int kMaxOps = 256;  // one generated trampoline each; see make_trampolines
constexpr size_t kDefaultMaxEntries = 4096;

#define QK_OK(call) STABLE_TORCH_ERROR_CODE_CHECK(call)

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

// Argument kinds, declared per op by Python (quack/dispatch/native.py).
enum ArgKind : int32_t {
  aFloat = 0,
  aInt = 1,
  aBool = 2,
  aStr = 3,
  aTensor = 4,
  aOptTensor = 5,
  aTensorList = 6,
  aFloatList = 7,
  aIntList = 8,
  aOptInt = 9,
  aOptFloat = 10,
};

// Launch recipe node kinds (shared with quack/dispatch/native.py).
enum Kind : int32_t {
  kNone = 0,
  kTensor = 1,      // idx = flat tensor slot, bits = optional one-byte dtype view
  kScalar = 2,      // idx = op argument, aux = list element or -1: forwarded at launch
  kOutTensor = 3,   // idx = which freshly allocated output (functional ops)
  kConstFloat = 5,
  kConstInt = 6,
  kConstBool = 7,
  kTuple = 8,        // children[idx .. idx+aux)
  kStaticTuple = 9,  // internal: static_arrays[idx]
};

enum Action : int32_t { kBody = 0, kNoop = 1, kLaunch = 2 };

// Key token tags (shared with quack/dispatch/key.py). A tensor starts with a header
// token >= 1 << 32 instead.
enum Tag : int64_t {
  tNoneTensor = -1,  // an absent optional tensor (it still owns a tensor slot)
  tFloat = 2,
  tInt = 3,
  tBool = 4,
  tStr = 5,
  tTensorList = 6,
  tFloatList = 7,
  tIntList = 8,
  tEmptyList = 9,
  tNone = 10,  // an absent optional scalar
};

// Output dims: (dConst, size, _) or (dLike, slot, dim).
enum DimKind : int64_t { dConst = 0, dLike = 1 };

// `bits` of a kScalar node: how the forwarded scalar reaches the kernel.
enum ScalarCast : int64_t { sAsIs = 0, sFloat = 1, sInt = 2 };

// Python's reference to the compiled function behind a launch entry, dropped when the
// entry dies (eviction, clear, or the last call still using it returning).
using ReleaseFn = void (*)(uint64_t chandle);
std::atomic<ReleaseFn> g_release{nullptr};

struct Node {
  int32_t kind;
  int32_t idx;
  int32_t aux;
  int64_t bits;
};

struct OutSpec {
  int64_t code;                               // dtype vocabulary code
  std::vector<std::array<int64_t, 3>> dims;  // see DimKind
};

struct Entry {
  uint64_t hash = 0;
  std::vector<int64_t> key;
  Action action = kBody;
  uint64_t chandle = 0;  // the compiled function Python keeps alive for this entry
  tvm::ffi::Function func{nullptr};
  std::vector<Node> nodes;
  std::vector<Node> children;
  std::vector<tvm::ffi::Array<tvm::ffi::Any>> static_arrays;
  std::vector<OutSpec> outs;
  mutable std::atomic<uint64_t> last_used{0};

  Entry() = default;
  Entry(const Entry&) = delete;
  Entry& operator=(const Entry&) = delete;
  // Calls into Python: never destroy an entry while holding an op's lock.
  ~Entry() {
    func = tvm::ffi::Function{nullptr};
    const ReleaseFn release = g_release.load();
    if (chandle != 0 && release != nullptr) release(chandle);
  }
};
using EntryPtr = std::shared_ptr<const Entry>;

// dtype vocabulary shared with spec.py: (DLPack code << 8) | bits, per torch dtype.
struct DType {
  int32_t shim = -1;  // libtorch's integer for this dtype, resolved at load time
  int64_t code = 0;
  int64_t itemsize = 0;
};
DType g_dtypes[14];
size_t g_n_dtypes = 0;
int32_t g_cuda = -1;

void init_dtypes() {
  const std::tuple<ScalarType, int64_t, int64_t> table[] = {
      {ScalarType::Float, (2 << 8) | 32, 4},
      {ScalarType::Half, (2 << 8) | 16, 2},
      {ScalarType::BFloat16, (4 << 8) | 16, 2},
      {ScalarType::Double, (2 << 8) | 64, 8},
      {ScalarType::Char, (0 << 8) | 8, 1},
      {ScalarType::Short, (0 << 8) | 16, 2},
      {ScalarType::Int, (0 << 8) | 32, 4},
      {ScalarType::Long, (0 << 8) | 64, 8},
      {ScalarType::Byte, (1 << 8) | 8, 1},
      {ScalarType::Bool, (6 << 8) | 8, 1},
      {ScalarType::Float8_e4m3fn, (10 << 8) | 8, 1},
      {ScalarType::Float8_e5m2, (12 << 8) | 8, 1},
      {ScalarType::Float8_e8m0fnu, (14 << 8) | 8, 1},
      {ScalarType::Float4_e2m1fn_x2, (17 << 8) | 4, 1},
  };
  for (const auto& [st, code, itemsize] : table) {
    try {
      g_dtypes[g_n_dtypes] = DType{sd::to<int32_t>(sd::from(st)), code, itemsize};
      ++g_n_dtypes;
    } catch (const std::exception&) {
      // not representable in this libtorch: tensors of that dtype go to the body
    }
  }
  g_cuda = aoti_torch_device_type_cuda();
}

inline const DType* dtype_of_shim(int32_t shim) {
  for (size_t i = 0; i < g_n_dtypes; ++i) {
    if (g_dtypes[i].shim == shim) return &g_dtypes[i];
  }
  return nullptr;
}

inline const DType* dtype_of_code(int64_t code) {
  for (size_t i = 0; i < g_n_dtypes; ++i) {
    if (g_dtypes[i].code == code) return &g_dtypes[i];
  }
  fail("quack: unknown dtype code " + std::to_string(code));
}

inline DLDataType dl_type(int64_t code) {
  const uint8_t c = static_cast<uint8_t>(code >> 8);
  return DLDataType{c, static_cast<uint8_t>(code & 0xff), static_cast<uint16_t>(c == 17 ? 2 : 1)};
}

inline uint64_t mix(uint64_t h, uint64_t v) {
  h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h * 0xff51afd7ed558ccdULL;
}

inline double bits_to_double(int64_t bits) {
  double x;
  std::memcpy(&x, &bits, 8);
  return x;
}

inline int64_t double_bits(double x) {
  int64_t bits;
  std::memcpy(&bits, &x, 8);
  return bits;
}

// Keeps a torch tensor alive inside an owning TVM-FFI tensor (tuple arguments).
struct KeepAlloc {
  AtenTensorHandle keep;
  void* data;
  void AllocData(DLTensor* t) const { t->data = data; }
  void FreeData(DLTensor*) const { aoti_torch_delete_tensor_object(keep); }
};

struct DimPolicy {
  int64_t mask;
  int32_t dim;
  int32_t nbins;
  const int64_t* bins;
};

struct Policies {
  DimPolicy recs[kMaxPolicies];
  size_t n = 0;
  // key.py: parse_policies accepts exactly the same records.
  bool parse(const int64_t* v, size_t len) {
    if (len > kMaxPolicyInts) return false;
    for (size_t j = 0; j < len; ++j) {
      if (v[j] <= -(int64_t{1} << 62) || v[j] >= (int64_t{1} << 62)) return false;
    }
    size_t i = 0;
    while (i < len) {
      if (i + 3 > len || n >= kMaxPolicies) return false;
      const int64_t nb = v[i + 2];
      if (nb < 0 || nb > kMaxBins || i + 3 + static_cast<size_t>(nb) > len) return false;
      if (v[i] < 0 || v[i] >= (int64_t{1} << kMaxSlots)) return false;
      if (v[i + 1] < -kMaxRank || v[i + 1] >= kMaxRank) return false;
      int64_t prev = 0;
      for (int64_t j = 0; j < nb; ++j) {
        if (v[i + 3 + j] <= prev) return false;
        prev = v[i + 3 + j];
      }
      recs[n++] = DimPolicy{v[i], static_cast<int32_t>(v[i + 1]), static_cast<int32_t>(nb),
                            v + i + 3};
      i += 3 + static_cast<size_t>(nb);
    }
    return true;
  }
};

// One decoded op argument.
struct ArgVal {
  int32_t kind = 0;
  bool none = false;
  double f = 0;
  int64_t i = 0;
  AtenTensorHandle t = nullptr;
  StableIValue* box = nullptr;   // optional's heap box
  StringHandle s = nullptr;
  const char* sdata = nullptr;
  size_t slen = 0;
  StableListHandle list = nullptr;
  uint32_t first = 0, count = 0;  // into the per-call pools
};

struct Slot {
  AtenTensorHandle h = nullptr;
  void* ptr = nullptr;
  uintptr_t base = 0;
  int64_t ndim = 0;
  int64_t* sizes = nullptr;
  int64_t* strides = nullptr;
  int32_t dev = 0;
  const DType* dt = nullptr;
};

// One call as the kernel sees it: decoded arguments, flat tensor slots, and the key.
//
// It also owns the op's inputs. A stable kernel must consume what is on its stack, so
// the destructor frees every input however the call ends, unless the body took the
// stack over (release_inputs). Tensor list elements are the lists' own handles
// (torch_list_get_item does not copy), so they follow the same rule.
struct Call {
  ArgVal args[kMaxArgs];
  size_t n_args = 0;
  bool owns_inputs = true;
  Slot slots[kMaxSlots];
  size_t n_slots = 0;
  AtenTensorHandle elems[kMaxPool];  // tensor list elements
  size_t n_elems = 0;
  double fpool[kMaxPool];
  int64_t ipool[kMaxPool];
  size_t n_f = 0, n_i = 0;
  int64_t key[kMaxKey];
  size_t len = 0;
  uint64_t hash = 0x243f6a8885a308d3ULL;
  int64_t dyn_sizes[kMaxDyn];
  size_t n_dyn = 0;
  int32_t dev = -1;
  bool ok = true;

  void release_inputs() { owns_inputs = false; }

  ~Call() {
    if (!owns_inputs) return;
    for (size_t i = 0; i < n_elems; ++i) aoti_torch_delete_tensor_object(elems[i]);
    for (size_t i = 0; i < n_args; ++i) {
      const ArgVal& a = args[i];
      switch (a.kind) {
        case aTensor: aoti_torch_delete_tensor_object(a.t); break;
        case aOptTensor:
          if (!a.none) aoti_torch_delete_tensor_object(a.t);
          [[fallthrough]];
        case aOptInt:
        case aOptFloat:
          if (!a.none) torch_delete_stable_ivalue(a.box);
          break;
        case aStr: torch_delete_string(a.s); break;
        case aTensorList:
        case aFloatList:
        case aIntList: torch_delete_list(a.list); break;
        default: break;
      }
    }
  }

  void push(int64_t v) {
    if (len < kMaxKey) key[len] = v;
    ++len;
    hash = mix(hash, static_cast<uint64_t>(v));
  }

  void push_tensor(AtenTensorHandle t, const Policies& pol) {
    if (n_slots >= kMaxSlots) {
      ok = false;
      return;
    }
    const size_t slot = n_slots++;
    Slot& s = slots[slot];
    if (t == nullptr) {
      push(tNoneTensor);
      return;
    }
    int32_t devtype, shim;
    int64_t numel, offset;
    bool contig;
    QK_OK(aoti_torch_get_device_type(t, &devtype));
    QK_OK(aoti_torch_get_dim(t, &s.ndim));
    QK_OK(aoti_torch_get_dtype(t, &shim));
    s.dt = dtype_of_shim(shim);
    if (devtype != g_cuda || s.ndim > 8 || s.dt == nullptr) {
      ok = false;
      return;
    }
    s.h = t;
    QK_OK(aoti_torch_get_data_ptr(t, &s.ptr));
    QK_OK(aoti_torch_get_sizes(t, &s.sizes));
    QK_OK(aoti_torch_get_strides(t, &s.strides));
    QK_OK(aoti_torch_get_storage_offset(t, &offset));
    QK_OK(aoti_torch_get_numel(t, &numel));
    QK_OK(aoti_torch_is_contiguous(t, &contig));
    QK_OK(aoti_torch_get_device_index(t, &s.dev));
    const uintptr_t ptr = reinterpret_cast<uintptr_t>(s.ptr);
    s.base = ptr == 0 ? 0 : ptr - static_cast<uintptr_t>(offset * s.dt->itemsize);
    // Earliest slot sharing this tensor's storage (same base pointer). Only "the
    // identical view" is distinguished from "some other overlap".
    int64_t alias = 0, same_view = 0;
    if (s.base != 0) {
      for (size_t j = 0; j < slot; ++j) {
        const Slot& o = slots[j];
        if (o.h != nullptr && o.base == s.base) {
          alias = static_cast<int64_t>(j) + 1;
          same_view = o.ptr == s.ptr && o.dt == s.dt && o.ndim == s.ndim &&
                      std::equal(o.sizes, o.sizes + o.ndim, s.sizes) &&
                      std::equal(o.strides, o.strides + o.ndim, s.strides);
          break;
        }
      }
    }
    const int64_t flags = (numel == 0 ? 1 : 0) | (contig ? 2 : 0) | (same_view ? 4 : 0);
    if (dev < 0) dev = s.dev;
    const int64_t align =
        ptr == 0 ? 256 : static_cast<int64_t>(std::min<uintptr_t>(ptr & (~ptr + 1), 256));
    push((s.dt->code << 32) | (s.ndim << 24) | (alias << 16) | (flags << 8) | 1);
    push((static_cast<int64_t>(s.dev) << 16) | align);
    for (int64_t i = 0; i < s.ndim; ++i) {
      const int64_t size = s.sizes[i];
      const DimPolicy* p = nullptr;
      for (size_t r = 0; r < pol.n; ++r) {
        const DimPolicy& rec = pol.recs[r];
        if (((rec.mask >> slot) & 1) && (rec.dim < 0 ? rec.dim + s.ndim : rec.dim) == i) {
          p = &rec;
          break;
        }
      }
      if (p == nullptr) {
        push(size);
      } else {
        int64_t bucket = 0;
        if (p->nbins > 0) {
          bucket = 1 + p->nbins;
          for (int32_t b = 0; b < p->nbins; ++b) {
            if (size <= p->bins[b]) {
              bucket = 1 + b;
              break;
            }
          }
        }
        size_t eq = 0;
        while (eq < n_dyn && dyn_sizes[eq] != size) ++eq;
        if (eq == n_dyn) {
          if (n_dyn >= kMaxDyn) {
            ok = false;
            return;
          }
          dyn_sizes[n_dyn++] = size;
        }
        push(-(1 + bucket + 256 * static_cast<int64_t>(eq)));
      }
      const int64_t st = s.strides[i];
      push(st <= 1 ? st : ((st & 1) ? -1 : std::min<int64_t>(st & (~st + 1), 128)));
    }
  }

  void push_string(const char* data, size_t n) {
    push(tStr);
    push(static_cast<int64_t>(n));
    for (size_t i = 0; i < n; i += 8) {
      int64_t chunk = 0;
      std::memcpy(&chunk, data + i, std::min<size_t>(8, n - i));
      push(chunk);
    }
  }
};

// Freshly allocated outputs of a functional op: freed unless handed to the caller.
struct Outputs {
  AtenTensorHandle h[kMaxOuts];
  size_t n = 0;
  bool released = false;
  ~Outputs() {
    for (size_t j = 0; j < n && !released; ++j) aoti_torch_delete_tensor_object(h[j]);
  }
};

// Makes `dev` the current CUDA device and points TVM-FFI at torch's current stream on it.
struct DeviceScope {
  int32_t dev;
  CUDAGuardHandle guard = nullptr;
  TVMFFIStreamHandle prev = nullptr;
  explicit DeviceScope(int32_t d) : dev(d) {
    QK_OK(aoti_torch_create_cuda_guard(dev, &guard));
    try {
      void* stream = nullptr;
      QK_OK(aoti_torch_get_current_cuda_stream(dev, &stream));
      if (TVMFFIEnvSetStream(kDLCUDA, dev, static_cast<TVMFFIStreamHandle>(stream), &prev) != 0) {
        fail("quack: could not bind TVM-FFI to the current CUDA stream");
      }
    } catch (...) {
      aoti_torch_delete_cuda_guard(guard);  // no destructor on constructor failure
      throw;
    }
  }
  ~DeviceScope() {
    TVMFFIEnvSetStream(kDLCUDA, dev, prev, nullptr);
    aoti_torch_delete_cuda_guard(guard);
  }
};

struct Pending {
  uint64_t chandle = 0;
  std::vector<Node> nodes, children;
  std::vector<OutSpec> outs;
  std::string error;
};
thread_local Pending t_pending;

using MissFn = int32_t (*)(int64_t op_id, const int64_t* key, int64_t len);
std::atomic<MissFn> g_miss{nullptr};

struct NativeOp {
  int64_t id = 0;
  std::string body_name;           // "<ns>::<name>__body": the op's Python body
  std::vector<int32_t> kinds;
  std::vector<int64_t> policy;    // static dim policies
  std::vector<uint8_t> pass_arg;  // scalar args kept out of the key
  int32_t policy_arg = -1;        // op argument (str) carrying per-call dim policies
  size_t n_returns = 0;
  std::atomic<bool> debug{false};
  bool debug_seen = false;
  std::vector<int64_t> last_key;
  std::shared_mutex mu;
  std::unordered_multimap<uint64_t, EntryPtr> entries;
  std::atomic<uint64_t> generation{0};  // bumped whenever the entries are dropped
  size_t max_entries = kDefaultMaxEntries;
  std::atomic<uint64_t> hits{0}, misses{0}, body_calls{0};

  // Decode the untyped stack into `c`, which takes ownership argument by argument.
  void decode(StableIValue* stack, Call& c) const {
    for (size_t i = 0; i < kinds.size(); ++i) {
      ArgVal& a = c.args[i];
      a.kind = kinds[i];
      c.n_args = i + 1;
      const StableIValue v = stack[i];
      switch (a.kind) {
        case aFloat: a.f = sd::to<double>(v); break;
        case aInt: a.i = sd::to<int64_t>(v); break;
        case aBool: a.i = sd::to<bool>(v); break;
        case aStr:
          a.s = sd::to<StringHandle>(v);
          QK_OK(torch_string_length(a.s, &a.slen));
          QK_OK(torch_string_c_str(a.s, &a.sdata));
          break;
        case aTensor: a.t = sd::to<AtenTensorHandle>(v); break;
        case aOptTensor:
        case aOptInt:
        case aOptFloat:
          a.box = sd::to<StableIValue*>(v);
          a.none = a.box == nullptr;
          if (!a.none) {
            if (a.kind == aOptTensor) a.t = sd::to<AtenTensorHandle>(*a.box);
            else if (a.kind == aOptInt) a.i = sd::to<int64_t>(*a.box);
            else a.f = sd::to<double>(*a.box);
          }
          break;
        case aTensorList:
        case aFloatList:
        case aIntList: {
          a.list = sd::to<StableListHandle>(v);
          size_t n;
          QK_OK(torch_list_size(a.list, &n));
          a.count = static_cast<uint32_t>(n);
          a.first = static_cast<uint32_t>(a.kind == aTensorList ? c.n_elems
                                          : a.kind == aFloatList ? c.n_f : c.n_i);
          if (a.first + n > kMaxPool) {
            c.ok = false;
            return;
          }
          for (size_t j = 0; j < n; ++j) {
            StableIValue e;
            QK_OK(torch_list_get_item(a.list, j, &e));
            if (a.kind == aTensorList) c.elems[c.n_elems++] = sd::to<AtenTensorHandle>(e);
            else if (a.kind == aFloatList) c.fpool[c.n_f++] = sd::to<double>(e);
            else c.ipool[c.n_i++] = sd::to<int64_t>(e);
          }
          break;
        }
        default: fail("quack: bad argument kind");
      }
    }
  }

  void make_key(Call& c) const {
    Policies pol;
    int64_t buf[kMaxPolicyInts];
    if (policy_arg >= 0) {
      // "mask,dim,nbins,b0,b1,...": per-call dim policies as a short string.
      const ArgVal& sv = c.args[policy_arg];
      size_t n = 0;
      int64_t cur = 0;
      bool neg = false, any = false;
      for (size_t k = 0; k < sv.slen; ++k) {
        const char ch = sv.sdata[k];
        if (ch >= '0' && ch <= '9') {
          if (cur > (INT64_MAX - 9) / 10) {
            c.ok = false;
            return;
          }
          cur = cur * 10 + (ch - '0');
          any = true;
        } else if (ch == '-' && !any && !neg) {
          neg = true;
        } else if (ch == ',' && any && n < kMaxPolicyInts) {
          buf[n++] = neg ? -cur : cur;
          cur = 0;
          neg = any = false;
        } else {
          c.ok = false;
          return;
        }
      }
      if (any) {
        if (n >= kMaxPolicyInts) {
          c.ok = false;
          return;
        }
        buf[n++] = neg ? -cur : cur;
      } else if (sv.slen > 0) {  // a trailing separator or sign
        c.ok = false;
        return;
      }
      c.ok = pol.parse(buf, n);
    } else {
      c.ok = pol.parse(policy.data(), policy.size());
    }
    for (size_t i = 0; i < c.n_args && c.ok; ++i) {
      const ArgVal& a = c.args[i];
      const bool pass = i < pass_arg.size() && pass_arg[i];
      switch (a.kind) {
        case aTensor: c.push_tensor(a.t, pol); break;
        case aOptTensor: c.push_tensor(a.none ? nullptr : a.t, pol); break;
        case aTensorList:
        case aFloatList:
        case aIntList:
          if (a.count == 0) {
            c.push(tEmptyList);
          } else if (a.kind == aTensorList) {
            c.push(tTensorList);
            c.push(a.count);
            for (uint32_t j = 0; j < a.count; ++j) c.push_tensor(c.elems[a.first + j], pol);
          } else if (a.kind == aFloatList) {
            c.push(tFloatList);
            c.push(a.count);
            if (!pass) {
              for (uint32_t j = 0; j < a.count; ++j) c.push(double_bits(c.fpool[a.first + j]));
            }
          } else {
            c.push(tIntList);
            c.push(a.count);
            if (!pass) {
              for (uint32_t j = 0; j < a.count; ++j) c.push(c.ipool[a.first + j]);
            }
          }
          break;
        case aOptFloat:
        case aFloat:
          if (a.none) {
            c.push(tNone);
          } else {
            c.push(tFloat);
            if (!pass) c.push(double_bits(a.f));
          }
          break;
        case aOptInt:
        case aInt:
          if (a.none) {
            c.push(tNone);
          } else {
            c.push(tInt);
            if (!pass) c.push(a.i);
          }
          break;
        case aBool:
          c.push(tBool);
          if (!pass) c.push(a.i);
          break;
        case aStr: c.push_string(a.sdata, a.slen); break;
        default: c.ok = false;
      }
    }
    c.ok = c.ok && c.len <= kMaxKey;
  }

  // Caller holds the lock (shared is enough).
  EntryPtr find(const Call& c) const {
    auto range = entries.equal_range(c.hash);
    for (auto it = range.first; it != range.second; ++it) {
      const auto& e = it->second;
      if (e->key.size() == c.len &&
          std::memcmp(e->key.data(), c.key, c.len * sizeof(int64_t)) == 0) {
        return e;
      }
    }
    return nullptr;
  }

  // Recency is measured in misses (no shared write on a hit between two misses), so
  // eviction is least-recently-used only up to that resolution.
  EntryPtr lookup(const Call& c) {
    std::shared_lock<std::shared_mutex> lk(mu);
    EntryPtr e = find(c);
    if (e != nullptr) {
      const uint64_t now = misses.load(std::memory_order_relaxed);
      if (e->last_used.load(std::memory_order_relaxed) != now) {
        e->last_used.store(now, std::memory_order_relaxed);
      }
    }
    return e;
  }

  // Caller holds the unique lock. When full, the least recently used quarter moves to
  // `dead`, for the caller to destroy once it has let go of the lock.
  void insert(EntryPtr e, std::vector<EntryPtr>& dead) {
    if (max_entries == 0) return;
    if (entries.size() >= max_entries) {
      std::vector<uint64_t> ages;
      ages.reserve(entries.size());
      for (const auto& kv : entries) ages.push_back(kv.second->last_used.load());
      const size_t drop = std::max<size_t>(1, entries.size() / 4);
      std::nth_element(ages.begin(), ages.begin() + (drop - 1), ages.end());
      const uint64_t cutoff = ages[drop - 1];
      for (auto it = entries.begin(); it != entries.end() && dead.size() < drop;) {
        if (it->second->last_used.load() <= cutoff) {
          dead.push_back(std::move(it->second));
          it = entries.erase(it);
        } else {
          ++it;
        }
      }
    }
    e->last_used.store(misses.load(std::memory_order_relaxed), std::memory_order_relaxed);
    const uint64_t h = e->hash;
    entries.emplace(h, std::move(e));
  }

  // Drop every entry. They are destroyed after the lock is released.
  void drop_entries() {
    decltype(entries) dead;
    std::unique_lock<std::shared_mutex> lk(mu);
    dead.swap(entries);
    generation.fetch_add(1);
  }

  std::shared_ptr<Entry> resolve_miss(const Call& c) {
    const MissFn miss = g_miss.load();
    if (miss == nullptr) fail("quack: dispatch is shut down");
    // The entry exists before Python hands over a reference, so that nothing can fail
    // between the hand-over and the entry owning it.
    auto e = std::make_shared<Entry>();
    e->hash = c.hash;
    e->key.assign(c.key, c.key + c.len);
    t_pending = Pending{};
    const int32_t status = miss(id, c.key, static_cast<int64_t>(c.len));
    if (status == kLaunch) e->chandle = t_pending.chandle;
    if (status < 0) fail(t_pending.error.empty() ? "quack: resolve failed" : t_pending.error);
    if (status != kLaunch) {
      e->action = status == kNoop ? kNoop : kBody;
      return e;
    }
    // A recipe is checked once, against the call that produced it: everything it
    // indexes (slots, ranks, list lengths) is part of the key its entry is filed under.
    auto check = [&](const Node& n) {
      const auto idx = static_cast<size_t>(n.idx);
      if (n.kind == kTensor && (n.idx < 0 || idx >= c.n_slots || c.slots[idx].h == nullptr)) {
        fail("quack: recipe binds a tensor the call does not have");
      } else if (n.kind == kTensor && n.bits != 0 &&
                 (c.slots[idx].dt->code != ((1 << 8) | 8) ||
                  (n.bits != ((14 << 8) | 8) && n.bits != ((17 << 8) | 4)))) {
        fail("quack: invalid uint8 tensor view");
      } else if (n.kind == kOutTensor && (n.idx < 0 || idx >= n_returns)) {
        fail("quack: recipe binds an output the op does not return");
      } else if (n.kind == kScalar) {
        if (n.idx < 0 || idx >= c.n_args) fail("quack: recipe forwards a missing argument");
        const ArgVal& v = c.args[idx];
        const bool list = v.kind == aFloatList || v.kind == aIntList;
        const bool number = v.kind == aFloat || v.kind == aInt || v.kind == aBool ||
                            ((v.kind == aOptFloat || v.kind == aOptInt) && !v.none);
        if (list ? (n.aux < 0 || static_cast<uint32_t>(n.aux) >= v.count) : !number) {
          fail("quack: recipe forwards a scalar the call does not have");
        }
      }
    };
    for (const Node& n : t_pending.children) check(n);
    for (const OutSpec& o : t_pending.outs) {
      if (o.dims.size() > static_cast<size_t>(kMaxRank)) fail("quack: output rank too large");
      for (const auto& dim : o.dims) {
        if (dim[0] == dConst ? dim[1] < 0
                             : (dim[1] < 0 || static_cast<size_t>(dim[1]) >= c.n_slots ||
                                c.slots[dim[1]].h == nullptr || dim[2] < 0 ||
                                dim[2] >= c.slots[dim[1]].ndim)) {
          fail("quack: bad output shape in recipe");
        }
      }
    }
    e->children = std::move(t_pending.children);
    for (Node n : t_pending.nodes) {
      check(n);
      if (n.kind == kTuple) {
        const int32_t cnt = n.aux;
        if (n.idx < 0 || cnt < 0 || static_cast<size_t>(cnt) > kMaxArgs ||
            static_cast<size_t>(n.idx + cnt) > e->children.size()) {
          fail("quack: bad tuple range");
        }
        bool all_const = true;
        for (int32_t k = 0; k < cnt; ++k) {
          const int32_t ck = e->children[n.idx + k].kind;
          all_const = all_const && ck != kTensor && ck != kScalar && ck != kOutTensor;
        }
        if (all_const) {
          tvm::ffi::Any elems[kMaxArgs];
          for (int32_t k = 0; k < cnt; ++k) {
            const Node& cn = e->children[n.idx + k];
            if (cn.kind == kConstFloat) elems[k] = bits_to_double(cn.bits);
            else if (cn.kind == kConstInt) elems[k] = cn.bits;
            else if (cn.kind == kConstBool) elems[k] = (cn.bits != 0);
          }
          n = Node{kStaticTuple, static_cast<int32_t>(e->static_arrays.size()), 0, 0};
          e->static_arrays.emplace_back(elems, elems + cnt);
        }
      }
      e->nodes.push_back(n);
    }
    if (e->nodes.size() > kMaxArgs) fail("quack: too many kernel args");
    e->outs = std::move(t_pending.outs);
    if (e->outs.size() != n_returns) fail("quack: recipe declares the wrong number of outputs");
    auto* obj = reinterpret_cast<TVMFFIObject*>(static_cast<uintptr_t>(t_pending.chandle));
    TVMFFIAny fa{};
    fa.type_index = obj->type_index;
    fa.v_obj = obj;
    e->func = tvm::ffi::AnyView::CopyFromTVMFFIAny(fa).cast<tvm::ffi::Function>();
    e->action = kLaunch;
    return e;
  }

  // Allocate a functional op's outputs: contiguous, shaped per the recipe.
  void allocate(const Entry& e, const Call& c, Outputs& outs, Slot* out_slots) const {
    for (const OutSpec& o : e.outs) {
      const DType* dt = dtype_of_code(o.code);
      int64_t sizes[kMaxRank], strides[kMaxRank];
      const int64_t nd = static_cast<int64_t>(o.dims.size());
      for (int64_t d = 0; d < nd; ++d) {
        const auto& dim = o.dims[d];  // validated when the recipe was recorded
        sizes[d] = dim[0] == dConst ? dim[1] : c.slots[dim[1]].sizes[dim[2]];
      }
      int64_t st = 1;
      for (int64_t d = nd - 1; d >= 0; --d) {
        strides[d] = st;
        if (__builtin_mul_overflow(st, std::max<int64_t>(sizes[d], 1), &st)) {
          fail("quack: output too large");
        }
      }
      Slot& s = out_slots[outs.n];
      QK_OK(aoti_torch_empty_strided(nd, sizes, strides, dt->shim, g_cuda, c.dev, &s.h));
      outs.h[outs.n++] = s.h;
      s.dt = dt;
      s.ndim = nd;
      s.dev = c.dev;
      QK_OK(aoti_torch_get_data_ptr(s.h, &s.ptr));
      QK_OK(aoti_torch_get_sizes(s.h, &s.sizes));
      QK_OK(aoti_torch_get_strides(s.h, &s.strides));
    }
  }

  // Bind the recipe's arguments to this call and invoke the kernel.
  void launch(const Entry& e, const Call& c, Outputs& outs) const {
    Slot out_slots[kMaxOuts];
    allocate(e, c, outs, out_slots);
    // Only top-level AnyViews borrow descriptors until CallPacked. Tuple elements
    // own their metadata, so repeated bindings don't consume additional slots.
    DLTensor dls[kMaxArgs];
    tvm::ffi::AnyView a[kMaxArgs];
    tvm::ffi::Any owners[kMaxArgs];
    size_t n_owner = 0;
    int32_t dev = -1;
    auto slot_of = [&](const Node& n) -> const Slot& {
      if (n.kind == kOutTensor) return out_slots[n.idx];
      if (static_cast<size_t>(n.idx) >= c.n_slots || c.slots[n.idx].h == nullptr) {
        fail("quack: recorded tensor slot is absent");
      }
      return c.slots[n.idx];
    };
    auto dl_of = [&](const Slot& s, const Node& n) {
      if (dev >= 0 && dev != s.dev) fail("quack: mixed devices");
      dev = s.dev;
      return DLTensor{s.ptr, DLDevice{kDLCUDA, s.dev}, static_cast<int32_t>(s.ndim),
                      dl_type(n.kind == kTensor && n.bits ? n.bits : s.dt->code),
                      s.sizes, s.strides, 0};
    };
    auto set_scalar = [&](const Node& n, auto& dst) {
      const ArgVal& v = c.args[n.idx];
      const bool is_float = v.kind == aFloat || v.kind == aOptFloat || v.kind == aFloatList;
      const double f = v.kind == aFloatList ? c.fpool[v.first + n.aux] : v.f;
      const int64_t i = v.kind == aIntList ? c.ipool[v.first + n.aux] : v.i;
      if (n.bits == sFloat) {
        dst = is_float ? f : static_cast<double>(i);
      } else if (n.bits == sInt) {
        // Out of int64's range, or NaN: Python's int() refuses those too.
        if (is_float && !(f >= -0x1p63 && f < 0x1p63)) fail("quack: scalar is not an integer");
        dst = is_float ? static_cast<int64_t>(f) : i;
      } else if (is_float) {
        dst = f;
      } else if (v.kind == aBool) {
        dst = (i != 0);
      } else {
        dst = i;
      }
    };
    for (size_t i = 0; i < e.nodes.size(); ++i) {
      const Node& n = e.nodes[i];
      switch (n.kind) {
        case kNone: a[i] = nullptr; break;
        case kTensor:
        case kOutTensor:
          dls[i] = dl_of(slot_of(n), n);
          a[i] = &dls[i];
          break;
        case kScalar: set_scalar(n, a[i]); break;
        case kConstFloat: a[i] = bits_to_double(n.bits); break;
        case kConstInt: a[i] = n.bits; break;
        case kConstBool: a[i] = (n.bits != 0); break;
        case kStaticTuple: a[i] = e.static_arrays[n.idx]; break;
        case kTuple: {
          tvm::ffi::Any elems[kMaxArgs];
          for (int32_t j = 0; j < n.aux; ++j) {
            const Node& cn = e.children[n.idx + j];
            switch (cn.kind) {
              case kNone: break;
              case kTensor:
              case kOutTensor: {
                const Slot& s = slot_of(cn);
                const DLTensor dl = dl_of(s, cn);
                AtenTensorHandle keep;
                QK_OK(aoti_torch_new_tensor_handle(s.h, &keep));
                elems[j] = tvm::ffi::Tensor::FromNDAllocStrided(
                    KeepAlloc{keep, s.ptr}, tvm::ffi::ShapeView(dl.shape, dl.ndim),
                    tvm::ffi::ShapeView(dl.strides, dl.ndim), dl.dtype, dl.device);
                break;
              }
              case kScalar: set_scalar(cn, elems[j]); break;
              case kConstFloat: elems[j] = bits_to_double(cn.bits); break;
              case kConstInt: elems[j] = cn.bits; break;
              case kConstBool: elems[j] = (cn.bits != 0); break;
              default: fail("quack: bad tuple child kind");
            }
          }
          auto arr = tvm::ffi::Array<tvm::ffi::Any>(elems, elems + n.aux);
          a[i] = arr;
          owners[n_owner++] = std::move(arr);
          break;
        }
        default: fail("quack: bad node kind");
      }
    }
    if (dev < 0) fail("quack: launch has no tensors");
    DeviceScope scope(dev);
    try {
      tvm::ffi::Any rv;
      e.func.CallPacked(tvm::ffi::PackedArgs(a, static_cast<int32_t>(e.nodes.size())), &rv);
    } catch (const tvm::ffi::Error& ex) {
      // The kernel checks its own contract (its argument errors are ValueError /
      // TypeError). Reaching that means resolve() chose a kernel that is not valid for
      // every call sharing this key: fail, never fall back. Anything else is the launch
      // itself failing (out of memory, a device error).
      const std::string kind = ex.kind();
      const bool contract = kind == "ValueError" || kind == "TypeError";
      fail(std::string(contract ? "quack: kernel rejected a call its key resolved to | "
                                : "quack: kernel launch failed | ") +
           ex.what());
    }
  }

  // The entry for this call's key, resolving it in Python the first time it is seen.
  EntryPtr find_or_resolve(const Call& c) {
    EntryPtr e = lookup(c);
    if (e != nullptr) {
      if (e->action == kLaunch) hits.fetch_add(1, std::memory_order_relaxed);
      return e;
    }
    misses.fetch_add(1, std::memory_order_relaxed);
    const uint64_t gen = generation.load();
    e = resolve_miss(c);
    std::vector<EntryPtr> dead;  // declared before the lock: destroyed after it
    std::unique_lock<std::shared_mutex> lk(mu);
    // Entries dropped while Python was resolving: this decision serves this call only.
    if (generation.load() != gen) return e;
    // Another thread resolved the same key first: keep one entry per key.
    if (EntryPtr other = find(c)) {
      dead.push_back(std::move(e));
      return other;
    }
    insert(e, dead);
    return e;
  }

  void call(StableIValue* stack, uint64_t num_args, uint64_t num_outputs) {
    if (num_args != kinds.size() || num_outputs != n_returns) {
      fail("quack: schema does not match the registered argument kinds");
    }
    Call c;
    decode(stack, c);
    if (c.ok) make_key(c);
    if (debug.load(std::memory_order_relaxed)) {
      std::unique_lock<std::shared_mutex> lk(mu);
      if (!debug_seen) last_key.assign(c.key, c.key + (c.ok ? c.len : 0));
      debug_seen = true;
    }
    // A call the key cannot describe (CPU tensors, exotic dtypes, ...) is a body call.
    const EntryPtr e = c.ok ? find_or_resolve(c) : nullptr;
    if (e == nullptr || e->action == kBody) {
      // The body takes the stack: it consumes the inputs and leaves the
      // op's results in their place.
      body_calls.fetch_add(1, std::memory_order_relaxed);
      c.release_inputs();
      t_pending.error.clear();
      if (torch_call_dispatcher(body_name.c_str(), "", stack, TORCH_ABI_VERSION) != 0) {
        fail(t_pending.error.empty() ? "quack: the op's body failed" : t_pending.error);
      }
      return;
    }
    Outputs outs;
    if (e->action == kLaunch) {
      launch(*e, c, outs);
    } else if (n_returns != 0) {
      fail("quack: a functional op cannot resolve to NOOP");
    }
    for (size_t j = 0; j < n_returns; ++j) stack[j] = sd::from(outs.h[j]);
    outs.released = true;
  }
};

NativeOp* g_ops[kMaxOps] = {};
std::atomic<int> g_n_ops{0};

template <int I>
void trampoline(StableIValue* stack, uint64_t num_args, uint64_t num_outputs) {
  g_ops[I]->call(stack, num_args, num_outputs);
}

using KernelFn = void (*)(StableIValue*, uint64_t, uint64_t);

template <int... I>
constexpr std::array<KernelFn, sizeof...(I)> make_trampolines(std::integer_sequence<int, I...>) {
  return {{&trampoline<I>...}};
}

constexpr auto g_trampolines = make_trampolines(std::make_integer_sequence<int, kMaxOps>{});

std::string g_last_error;

}  // namespace

#define QK_API extern "C" __attribute__((visibility("default")))

// Every entry point returns < 0 on failure; quack_last_error() says why.
QK_API const char* quack_last_error() { return g_last_error.c_str(); }

QK_API void quack_set_miss(MissFn fn) { g_miss.store(fn); }

QK_API void quack_set_release(ReleaseFn fn) { g_release.store(fn); }

QK_API int64_t quack_register_op(const char* ns, const char* name, const int32_t* kinds,
                                 int64_t n_args, int64_t n_returns,
                                 const int64_t* policy, int64_t n_policy,
                                 const uint8_t* pass_arg, int32_t policy_arg) {
  try {
    if (g_n_dtypes == 0) init_dtypes();
    const int id = g_n_ops.load();
    if (id >= kMaxOps) fail("quack: too many native ops");
    if (n_args > static_cast<int64_t>(kMaxArgs) || n_returns > static_cast<int64_t>(kMaxOuts)) {
      fail("quack: too many arguments or returns");
    }
    auto* op = new NativeOp();  // immortal: outlives every compiled graph
    op->id = id;
    op->body_name = std::string(ns) + "::" + name + "__body";
    op->kinds.assign(kinds, kinds + n_args);
    op->policy.assign(policy, policy + n_policy);
    op->pass_arg.assign(pass_arg, pass_arg + n_args);
    op->policy_arg = policy_arg;
    op->n_returns = static_cast<size_t>(n_returns);
    g_ops[id] = op;
    auto* lib = new sd::StableLibrary(sd::StableLibrary::Kind::IMPL, ns, "CUDA", __FILE__, __LINE__);
    lib->impl(name, g_trampolines[id]);
    g_n_ops.store(id + 1);
    return id;
  } catch (const std::exception& e) {
    g_last_error = e.what();
    return -1;
  }
}

// Called by Python from inside the miss callback, before it returns kLaunch.
// nodes / children: 4 ints each (kind, idx, aux, bits); outs: per output
// [dtype code, ndim, (kind, a, b) * ndim].
QK_API void quack_set_recipe(uint64_t chandle, const int64_t* nodes, int64_t n_nodes,
                             const int64_t* children, int64_t n_children, const int64_t* outs,
                             int64_t n_outs) {
  auto to_nodes = [](const int64_t* v, int64_t n) {
    std::vector<Node> r;
    for (int64_t i = 0; i < n; ++i) {
      r.push_back(Node{static_cast<int32_t>(v[4 * i]), static_cast<int32_t>(v[4 * i + 1]),
                       static_cast<int32_t>(v[4 * i + 2]), v[4 * i + 3]});
    }
    return r;
  };
  t_pending.chandle = chandle;
  t_pending.nodes = to_nodes(nodes, n_nodes);
  t_pending.children = to_nodes(children, n_children);
  t_pending.outs.clear();
  for (int64_t j = 0; j < n_outs; ++j) {
    OutSpec o;
    o.code = *outs++;
    const int64_t nd = *outs++;
    for (int64_t d = 0; d < nd; ++d, outs += 3) o.dims.push_back({outs[0], outs[1], outs[2]});
    t_pending.outs.push_back(std::move(o));
  }
}

// Called by Python from inside the miss callback, before it returns -1.
QK_API void quack_set_error(const char* msg) { t_pending.error = msg; }

QK_API void quack_stats(int64_t id, uint64_t* out) {
  NativeOp* k = g_ops[id];
  std::shared_lock<std::shared_mutex> lk(k->mu);
  uint64_t native = 0;
  for (const auto& kv : k->entries) native += kv.second->action == kLaunch;
  out[0] = k->hits.load();
  out[1] = k->misses.load();
  out[2] = k->body_calls.load();
  out[3] = k->entries.size();
  out[4] = native;
}

QK_API void quack_clear(int64_t id) { g_ops[id]->drop_entries(); }

QK_API void quack_set_max_entries(int64_t id, uint64_t n) {
  NativeOp* k = g_ops[id];
  bool over;
  {
    std::unique_lock<std::shared_mutex> lk(k->mu);
    k->max_entries = n;
    over = k->entries.size() > n;
  }
  if (over) k->drop_entries();
}

QK_API void quack_set_debug(int64_t id, int32_t on) {
  NativeOp* k = g_ops[id];
  std::unique_lock<std::shared_mutex> lk(k->mu);
  k->debug.store(on != 0);
  k->debug_seen = false;
}

QK_API int64_t quack_last_key(int64_t id, int64_t* out, int64_t cap) {
  NativeOp* k = g_ops[id];
  std::shared_lock<std::shared_mutex> lk(k->mu);
  const int64_t n = static_cast<int64_t>(k->last_key.size());
  std::memcpy(out, k->last_key.data(), sizeof(int64_t) * static_cast<size_t>(std::min(n, cap)));
  return n;
}

// atexit, while the interpreter is alive: recorded functions are Python-owned. Python
// has joined its own threads by now. Nothing here waits for a daemon or foreign thread
// that is still inside an op: a call that starts later gets no callbacks (a new key
// fails, an entry dies without telling Python), but one already under way may still be
// about to make one. As with any extension, such calls must finish before the
// interpreter is torn down.
QK_API void quack_shutdown() {
  for (int i = 0; i < g_n_ops.load(); ++i) g_ops[i]->drop_entries();
  g_release.store(nullptr);
  g_miss.store(nullptr);
}
