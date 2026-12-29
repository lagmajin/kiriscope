// Mode 0 preserves source-linear values. Modes 1/2/3 render SDR in Rec.709 primaries.
struct DisplayConfig {int mode=0;float white=203,peak=1000,exposure=0;};
__device__ float unit(float v){return fminf(1.f,fmaxf(0.f,v));}
__device__ float rec709(float v){return v<.018f?4.5f*v:1.099f*powf(v,.45f)-.099f;}
__device__ float srgb(float v){return v<=.0031308f?12.92f*v:1.055f*powf(v,1.f/2.4f)-.055f;}
__device__ float4 displayRGB(float4 v, Metadata m,DisplayConfig cfg){
    if(!cfg.mode)return v;
    float r=v.x,g=v.y,b=v.z;
    if(m.primaries==9){
        r=1.660491f*v.x-.587641f*v.y-.072850f*v.z;
        g=-.124550f*v.x+1.132900f*v.y-.008350f*v.z;
        b=-.018151f*v.x-.100579f*v.y+1.118730f*v.z;
    }else if(m.primaries==12){
        r=1.224940f*v.x-.224940f*v.y;
        g=-.042057f*v.x+1.042057f*v.y;
        b=-.019638f*v.x-.078636f*v.y+1.098274f*v.z;
    }
    float y=.2126f*r+.7152f*g+.0722f*b;
    if(y<=1e-9f)return make_float4(0,0,0,1);
    float gain=exp2f(cfg.exposure);
    float mapped=unit(y*gain);
    if(m.transfer==16||m.transfer==18){
        // PQ is relative to 10000 nits. HLG uses a configurable reference display.
        float gamma=fmaxf(1.f,1.2f+.42f*log10f(cfg.peak/1000.f));
        float light=m.transfer==16?10000.f*y:cfg.peak*powf(y,gamma);
        float x=light*gain/cfg.white,wp=cfg.peak/cfg.white;
        mapped=unit(x*(1+x/(wp*wp))/(1+x));
    }
    // Compress out-of-gamut chroma towards neutral, preserving mapped luminance.
    float k=mapped/y,lo=fminf(r,fminf(g,b))-y,hi=fmaxf(r,fmaxf(g,b))-y;
    if(lo<0)k=fminf(k,-mapped/lo);
    if(hi>0)k=fminf(k,(1-mapped)/hi);
    r=unit(mapped+k*(r-y));g=unit(mapped+k*(g-y));b=unit(mapped+k*(b-y));
    if(cfg.mode==2)return make_float4(rec709(r),rec709(g),rec709(b),1);
    if(cfg.mode==3)return make_float4(srgb(r),srgb(g),srgb(b),1);
    return make_float4(r,g,b,1);
}
