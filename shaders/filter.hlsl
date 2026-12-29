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
#include "parallax.hlsli"
#define STUDIO_DST uint unusedArg
#define TO_UINT asuint
#define TO_FLOAT asfloat
#include "studio.inc"
#include "resident.inc"
#include "lk.inc"
#include "pyramid.inc"
#include "recovery.inc"
#include "spatial.inc"
#include "vision.hlsli"
#include "vision_tiles.hlsli"
[numthreads(16,16,1)]
void main(uint3 p : SV_DispatchThreadID, uint3 group : SV_GroupID, uint lane : SV_GroupIndex) {
    if (sobel==38) { tiledSpectrum(group.x,lane); return; }
    if (sobel>=29) { residentFeatures(p.xy,group.x,lane); return; }
    if (sobel>=22) { visionPixel(p.xy); return; }
    if (sobel>=17) { spatial(group.x,group.y,lane,0); return; }
    if (sobel>=15) { recovery(group.x*256+lane,0); return; }
    if (sobel==14) { propagateFlow(group.x*256+lane,0); return; }
    if (sobel>=9 && sobel<=12) { buildScale(group.x*256+lane,0); return; }
    if (sobel==8 || sobel==13) { lkGroup(group.x,lane,0); return; }
    if (sobel==7) { residentPixel(group.x*256+lane,0); return; }
    if (sobel>=5) { studioPixel(group.x*256+lane,0); return; }
    if (sobel>=2) { parallax(group.x,lane); return; }
    if (p.x < w && p.y < h)
        dst[p.y*w+p.x] = filterPixel(int(p.x),int(p.y));
}
