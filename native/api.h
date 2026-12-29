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
  uint shaderOp(uint batch) const {
    if(op==13 && batch==43){
      if(sobel==29)return 43;
      if(sobel==31)return 44;
      if(sobel==32)return 45;
      if(sobel==42)return 46;
    }
    return sobel;
  }
  uint groupsX() const {
    if(sobel==55)return (w+47)/48;
    if(sobel==53||sobel==54)return (w+63)/64;
    if(sobel==52)return ((w&65535)+15)/16;
    if(sobel==49||sobel==50)return (w+255)/256;
    if(sobel==47||sobel==48||sobel==51)return (w+15)/16;
    if(sobel==38)return (level&1?w:h)*(1+((level>>2)&0xffff));
    if(sobel==41)return (w+15)/16;
    if(sobel==34 && !(level&0x80000000u))return 256;
    if(sobel==32)return 256;
    if(sobel==42)return ((level>>1)&4095)+1;
    if(sobel==35)return (((level>>1)&4095)+256)/256;
    if(sobel==36)return 8192;
    if(sobel>=33)return 1;
    return sobel>=2&&sobel<17?level:(w+15)/16;
  }
  uint groupsY() const {return sobel==52?((h&65535)+15)/16:sobel>=32 && sobel!=41 && sobel!=47 && sobel!=48 && sobel!=51 && sobel!=53 && sobel!=54 && sobel!=55?1:(h+15)/16;}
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
      if(r->sobel<22 || (r->sobel>43 && (r->sobel<47||r->sobel>55)))throw std::runtime_error("Invalid vision operation");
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
