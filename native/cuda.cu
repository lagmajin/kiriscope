#include "api.h"
#include <cuda_runtime.h>

struct Filter {
  const uint *src;
  uint w, h, sobel, level;
  __device__ int clamp(int v, int lo, int hi) { return min(hi, max(lo, v)); }
#define FN __device__
#include "../shaders/filter.inc"
#define STUDIO_DST uint *dst
#define TO_UINT __float_as_uint
#define TO_FLOAT __uint_as_float
#include "../shaders/studio.inc"
#include "../shaders/resident.inc"
#include "../shaders/lk.inc"
#include "../shaders/pyramid.inc"
#include "../shaders/recovery.inc"
#include "../shaders/spatial.inc"
#undef STUDIO_DST
#undef TO_UINT
#undef TO_FLOAT
};
__global__ void studioKernel(Filter f,uint *dst){
  if(f.sobel>=17)f.spatial(blockIdx.x,blockIdx.y,threadIdx.x,dst);
  else if(f.sobel>=15)f.recovery(blockIdx.x*256+threadIdx.x,dst);
  else if(f.sobel==14)f.propagateFlow(blockIdx.x*256+threadIdx.x,dst);
  else if(f.sobel>=9 && f.sobel<=12)f.buildScale(blockIdx.x*256+threadIdx.x,dst);
  else if(f.sobel==8||f.sobel==13)f.lkGroup(blockIdx.x,threadIdx.x,dst);
  else if(f.sobel==7)f.residentPixel(blockIdx.x*256+threadIdx.x,dst);
  else f.studioPixel(blockIdx.x*256+threadIdx.x,dst);
}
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
struct Device {
  using Storage = Buffer;
  cudaStream_t stream;
  Device() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
  ~Device() { cudaStreamDestroy(stream); }
  Storage *allocate(size_t n) { return new Buffer(n); }
  void upload(Buffer &b, Request &r) {
    check(cudaMemcpy(b.ptr, r.host, r.bytes(), cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(nullptr));
  }
  void download(Buffer &a, Request &r) {
    check(cudaMemcpy(r.host, a.ptr, r.bytes(), cudaMemcpyDeviceToHost));
  }
  void dispatch(Buffer &a, Buffer &b, Request &r) {
    Filter f{a.ptr, r.w, r.h, r.sobel, r.level};
    if(r.op==12 && r.sobel>=17) studioKernel<<<dim3((r.w+15)/16,(r.h+15)/16),256,0,stream>>>(f,b.ptr);
    else if(r.op==12) studioKernel<<<r.level,256,0,stream>>>(f,b.ptr);
    else apply<<<dim3((r.w + 15) / 16, (r.h + 15) / 16), dim3(16, 16), 0, stream>>>(
        f, b.ptr);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));
  }
};
EXPORT int kiriscope_v2_cuda(void **state, Request *r) {
  if(r->op==14 && r->src){ r->dst=static_cast<Buffer*>(r->src)->ptr;return 0; }
  return invoke<Device>(state, r);
}
#include "tracking.cuh"

struct Curve { unsigned char values[256]; };
__global__ void applyCurve(Filter f, uint *dst, Curve curve) {
  uint x=blockIdx.x*blockDim.x+threadIdx.x;
  uint y=blockIdx.y*blockDim.y+threadIdx.y;
  if (x<f.w && y<f.h)
    dst[y*f.w+x]=uint(curve.values[f.filterPixel(x,y)&255u])*65793u;
}
EXPORT int kiriscope_curve_v1(void *state, Request *r, const Curve *curve) {
  auto stream=static_cast<Device*>(state)->stream;
  Filter f{static_cast<Buffer*>(r->src)->ptr,r->w,r->h,r->sobel,256};
  auto dst=static_cast<Buffer*>(r->dst)->ptr;
  applyCurve<<<dim3((r->w+15)/16,(r->h+15)/16),dim3(16,16),0,stream>>>(f,dst,*curve);
  auto e=cudaGetLastError();
  if (e==cudaSuccess) e=cudaStreamSynchronize(stream);
  if (e==cudaSuccess) return 0;
  std::snprintf(r->error,512,"%s",cudaGetErrorString(e));
  return 1;
}
#include "video.cuh"
#include "parallax.cuh"
