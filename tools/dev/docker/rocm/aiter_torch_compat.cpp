// Lets AITER's prebuilt modules (built against torch < 2.14) load into torch >= 2.14.
//
// torch 2.14 added a trailing `CUDAErrorLogCapture* error_log = nullptr` parameter to
// c10::cuda::c10_cuda_check_implementation (c10/cuda/CUDAException.h). Modules compiled
// against the old header reference the 5-argument symbol, which newer libc10_hip.so no
// longer exports; this library defines it and forwards with the parameter's default.
// It is the only symbol the AITER v0.1.33 modules miss against torch 2.16 (checked with
// nm against torch, ROCm, libc/libstdc++ and libpython).
#include <cstdint>

namespace c10::cuda {
struct CUDAErrorLogCapture;

__attribute__((visibility("default"))) void c10_cuda_check_implementation(
    int32_t err, const char* filename, const char* function_name, uint32_t line_number,
    bool include_device_assertions, CUDAErrorLogCapture* error_log);

__attribute__((visibility("default"))) void c10_cuda_check_implementation(
    int32_t err, const char* filename, const char* function_name, uint32_t line_number,
    bool include_device_assertions) {
  c10_cuda_check_implementation(err, filename, function_name, line_number,
                                include_device_assertions, nullptr);
}
}  // namespace c10::cuda
