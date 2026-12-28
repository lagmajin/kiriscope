// Optional CUDA reference. Use a single stream and persist both filters and
// buffers.
#include <chrono>
#include <cstdio>
#include <memory>
#include <opencv2/core/cuda.hpp>
#include <opencv2/cudaarithm.hpp>
#include <opencv2/cudafilters.hpp>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace cv;
using namespace cv::cuda;
using Clock = std::chrono::steady_clock;

namespace {
struct Reference {
  Stream stream;
  GpuMat input, graded, blurred, history, next, planes[4], mapped[4];
  Ptr<LookUpTable> lut[4];
  Ptr<Filter> gaussian;
  int channels;

  Reference(int c, const unsigned char *curve) : channels(c) {
    if (c == 3) {
      Mat rgb(1, 256, CV_8UC3);
      for (int i = 0; i < 256; ++i)
        for (int k = 0; k < 3; ++k)
          rgb.data[3 * i + k] = curve[256 * k + i];
      lut[0] = createLookUpTable(rgb);
    } else {
      for (int k = 0; k < 3; ++k)
        lut[k] = createLookUpTable(
            Mat(1, 256, CV_8U, const_cast<uchar *>(curve + 256 * k)));
    }
    int type = CV_MAKETYPE(CV_8U, c);
    gaussian = createGaussianFilter(type, type, Size(11, 11), 1.5, 1.5,
                                    BORDER_REPLICATE, BORDER_REPLICATE);
  }

  void grade() {
    if (channels == 3)
      lut[0]->transform(input, graded, stream);
    else {
      // CUDA LUT supports one or three channels. Alpha is identity here.
      cv::cuda::split(input, planes, stream);
      for (int k = 0; k < 3; ++k)
        lut[k]->transform(planes[k], mapped[k], stream);
      mapped[3] = planes[3];
      cv::cuda::merge(mapped, 4, graded, stream);
    }
  }
  long long compare(int mode, int w, int h, uchar *src, uchar *dst, bool cut) {
    int type = CV_MAKETYPE(CV_8U, channels);
    Mat a(h, w, type, src), b(h, w, type, dst);
    input.upload(a, stream);
    stream.waitForCompletion();
    auto start = Clock::now();
    if (mode != 1)
      grade();
    if (mode != 0)
      gaussian->apply(mode == 1 ? input : graded, blurred, stream);
    if (mode == 2) {
      if (cut)
        blurred.copyTo(next, stream);
      else
        cv::cuda::addWeighted(blurred, .75, history, .25, 0, next, -1, stream);
      std::swap(history, next);
    }
    stream.waitForCompletion();
    auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                  Clock::now() - start)
                  .count();
    (mode == 0 ? graded : mode == 1 ? blurred : history).download(b, stream);
    stream.waitForCompletion();
    return ns;
  }
};
std::unique_ptr<Reference> refGPU;
} // namespace
API int configure(int c, const uchar *curve, int) {
  try {
    if (getCudaEnabledDeviceCount() < 1)
      return -1;
    refGPU = std::make_unique<Reference>(c, curve);
    return 0;
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return -1;
  }
}
API long long compareCuda(int mode, int w, int h, uchar *src, uchar *dst,
                          int cut) {
  try {
    return refGPU->compare(mode, w, h, src, dst, cut != 0);
  } catch (const std::exception &ex) {
    std::fprintf(stderr, "%s\n", ex.what());
    return -1;
  }
}
API void closeCuda() { refGPU.reset(); }
