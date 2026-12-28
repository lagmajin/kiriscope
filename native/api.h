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
// D validates dimensions and owns both buffers and a 512-byte error field.
#define ARGS                                                                   \
  const uint *input, uint *output, uint w, uint h, uint sobel, uint level,     \
      char *error
#define FAIL_HANDLER                                                           \
  catch (const std::exception &e) {                                            \
    std::snprintf(error, 512, "%s", e.what());                                 \
    return 1;                                                                  \
  }
