#include "api.h"
#include <cuda_runtime.h>

struct Filter {
  const uint *src;
  uint w, h, sobel, level;
  __device__ int clamp(int v, int lo, int hi) { return min(hi, max(lo, v)); }
#define FN __device__
#include "../shaders/filter.inc"
};
__global__ void apply(Filter f, uint *dst) {
  uint x = blockIdx.x * blockDim.x + threadIdx.x;
  uint y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x < f.w && y < f.h)
    dst[y * f.w + x] = f.filterPixel(x, y);
}
static void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(e));
}
struct Buffer {
  uint *ptr;
  explicit Buffer(size_t bytes) { check(cudaMalloc(&ptr, bytes)); }
  ~Buffer() { cudaFree(ptr); }
};
EXPORT int kiriscope_v1_cuda(ARGS) try {
  size_t bytes = size_t(w) * h * 4;
  Buffer src(bytes), dst(bytes);
  check(cudaMemcpy(src.ptr, input, bytes, cudaMemcpyHostToDevice));
  Filter f{src.ptr, w, h, sobel, level};
  apply<<<dim3((w + 15) / 16, (h + 15) / 16), dim3(16, 16)>>>(f, dst.ptr);
  check(cudaGetLastError());
  check(cudaMemcpy(output, dst.ptr, bytes, cudaMemcpyDeviceToHost));
  return 0;
}
FAIL_HANDLER
