#pragma once
#include "api.h"
#include <cstddef>
#include <cstring>
#include <vector>

struct VideoJob {
  int op, w, h, c;
  void *frame, *scratch, *history;
  unsigned char *host;
  unsigned char lut[1024];
  int mapped, radius, straight, blend;
  float weights[33];
  char error[512];
};
static_assert(offsetof(VideoJob, error) == 1220);
constexpr size_t paramBytes =
    offsetof(VideoJob, error) - offsetof(VideoJob, lut);

// Expand/compact directly in mapped staging memory, avoiding another frame
// copy.
#if defined(_M_X64)
#include <intrin.h>
#include <tmmintrin.h>
static bool byteShuffle() {
  int regs[4]{};
  __cpuid(regs, 1);
  return (regs[2] & (1 << 9)) != 0;
}
#if defined(__clang__)
__attribute__((target("ssse3")))
#endif
static size_t shufflePixels(VideoJob &j, unsigned char *gpu, unsigned char *cpu,
                            size_t n) {
  size_t i = 0;
  if (!j.op) {
    const auto mask =
        _mm_setr_epi8(0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11, -1);
    for (; i + 6 <= n; i += 4) {
      auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(cpu + 3 * i));
      _mm_storeu_si128(
          reinterpret_cast<__m128i *>(gpu + 4 * i),
          _mm_or_si128(_mm_shuffle_epi8(v, mask), _mm_set1_epi32(-16777216)));
    }
  } else {
    const auto mask =
        _mm_setr_epi8(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1);
    // The following group or scalar tail overwrites the four excess bytes.
    for (; i + 6 <= n; i += 4) {
      auto v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(gpu + 4 * i));
      _mm_storeu_si128(reinterpret_cast<__m128i *>(cpu + 3 * i),
                       _mm_shuffle_epi8(v, mask));
    }
  }
  return i;
}
#endif
static void transfer(VideoJob &j, void *mapped) {
  auto gpu = static_cast<unsigned char *>(mapped);
  auto cpu = j.host;
  size_t n = size_t(j.w) * j.h;
  if (j.c == 4) {
    if (j.op)
      std::memcpy(cpu, gpu, n * 4);
    else
      std::memcpy(gpu, cpu, n * 4);
    return;
  }
  size_t i = 0;
#if defined(_M_X64)
  static const bool supported = byteShuffle();
  if (supported)
    i = shufflePixels(j, gpu, cpu, n);
#endif
  for (; i < n; ++i) {
    if (j.op)
      std::memcpy(cpu + 3 * i, gpu + 4 * i, 3);
    else {
      std::memcpy(gpu + 4 * i, cpu + 3 * i, 3);
      gpu[4 * i + 3] = 255;
    }
  }
}

template <class Device> int submitVideo(void *state, VideoJob *j) noexcept {
  try {
    using Storage = typename Device::Storage;
    auto &dev = *static_cast<Device *>(state);
    auto &frame = *static_cast<Storage *>(j->frame);
    if (j->op == 0 || j->op == 1) {
      Request r{};
      r.w = j->w;
      r.h = j->h;
      if (!j->op)
        dev.upload(frame, r, j);
      else
        dev.download(frame, r, j);
    } else
      dev.video(*j);
    return 0;
  } catch (const std::exception &e) {
    std::snprintf(j->error, sizeof(j->error), "%s", e.what());
    return 1;
  } catch (...) {
    std::snprintf(j->error, sizeof(j->error), "Video dispatch failed");
    return 1;
  }
}
