#pragma once
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C" __attribute__((visibility("default")))
#endif
using uint = uint32_t;
// ABI v2: each operation is synchronous. D owns the pool and graph.
struct Request {
  uint op, w, h, sobel, level;
  void *src, *dst;
  uint *host;
  char error[512];
  size_t bytes() const { return size_t(w) * h * 4; }
};

template <class Device> int invoke(void **state, Request *r) noexcept {
  try {
    auto d = static_cast<Device *>(*state);
    using B = typename Device::Storage;
    auto a = static_cast<B *>(r->src);
    auto b = static_cast<B *>(r->dst);
    switch (r->op) {
    case 0:
      *state = new Device;
      break;
    case 1:
      delete d;
      *state = nullptr;
      break;
    case 2:
      r->dst = d->allocate(r->bytes());
      break;
    case 3:
      delete a;
      break;
    case 4:
      d->upload(*b, *r);
      break;
#ifdef KIRI_PATCH_SEARCH
    case 11:
      d->streamPatch(*a,*b,*r);
      break;
    case 10:
      d->upload(*b,*r);
      break;
    case 9:
      r->sobel=4;
      d->dispatch(*a,*b,*r);
      break;
    case 7:
    case 8:
      r->sobel = r->op == 7 ? 2 : 3;
      d->dispatch(*a, *b, *r);
      break;
#endif
#ifdef KIRI_PATCH_SEARCH
    case 13:
      if(r->sobel<22 || r->sobel>28)throw std::runtime_error("Invalid vision operation");
      d->dispatch(*a,*b,*r);
      break;
#endif
    case 12:
      if (r->sobel < 5 || r->sobel > 21) throw std::runtime_error("Invalid studio operation");
      d->dispatch(*a,*b,*r);
      break;
    case 5:
      if (r->sobel > 1) throw std::runtime_error("Invalid filter");
      d->dispatch(*a, *b, *r);
      break;
    case 6:
      d->download(*a, *r);
      break;
    default:
      throw std::runtime_error("Bad operation");
    }
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(r->error, 512, "%s", e.what());
    return 1;
  } catch (...) {
    std::snprintf(r->error, 512, "GPU failure");
    return 1;
  }
}
