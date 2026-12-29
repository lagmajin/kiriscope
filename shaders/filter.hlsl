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
    if(sobel==52){
        uint nx=w&65535,ny=h&65535;
        if(p.x>=nx || p.y>=ny)return;
        float2 f=float2(min(p.x,nx-p.x),min(p.y,ny-p.y))/float2(nx,ny);
        float neg=-dot(f,f);
        float lower=asfloat((w>>16)|(h&0xffff0000u));
        float gain=(1-exp(neg*lower))*exp(neg*asfloat(level));
        uint i=p.y*nx+p.x;
        writeZ(i,readZ(i)*gain);
        return;
    }
    if(sobel==47 || sobel==48 || sobel==51){
        if(p.x>=w || p.y>=h)return;
        float2 f=float2(min(p.x,w-p.x),min(p.y,h-p.y))/float2(w,h);
        float gain=exp(-dot(f,f)*asfloat(level));
        uint idx=p.y*w+p.x;
        writeZ(idx,readZ(idx)*(sobel==47?gain:(sobel==51?2:1)-gain));
        return;
    }
    if(sobel==49 || sobel==50){
        uint i=group.x*256+lane;
        if(i>=w)return;
        if(sobel==49){
            dst[20+2*i]=src[POINTS+12*i];
            dst[21+2*i]=src[POINTS+12*i+1];
        }else dst[level+i]=src[1026+i];
        return;
    }
    if (sobel==41) {
        uint2 a=p.xy%16;
        if(p.x<w && p.y<h){
            float2 v=0;
            if(!level)v=readZ(p.y*w+p.x);
            else{
                // Last radix of the transposed axis; fold the return transpose into its store.
                uint r=(level>>2)&65535,span=level>>18;
                bool inv=(level&2)!=0;
                [loop]for(uint j=0;j<r;j++){
                    float phase=(inv?6.28318530718:-6.28318530718)*float((j*p.x)%w)/w;
                    v+=rotatePhase(readZ(p.y*w+p.x%span+j*span),phase);
                }
                if(inv)v/=r;
            }
            fftTile[a.y*17+a.x]=v;
        }
        GroupMemoryBarrierWithGroupSync();
        uint2 q=group.yx*16+a;
        if(q.x<h && q.y<w)writeZ(q.y*h+q.x,fftTile[a.x*17+a.y]);
        return;
    }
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
