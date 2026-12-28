StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
struct Params { uint width, height, useSobel, cutoff; };
#ifdef __spirv__
[[vk::push_constant]] ConstantBuffer<Params> config;
#else
ConstantBuffer<Params> config : register(b0);
#endif
#define w config.width
#define h config.height
#define sobel config.useSobel
#define level config.cutoff
#define FN
#include "filter.inc"
[numthreads(16,16,1)]
void main(uint3 p : SV_DispatchThreadID) {
    if (p.x < w && p.y < h)
        dst[p.y*w+p.x] = filterPixel(int(p.x),int(p.y));
}
