// One uint per pixel on device, including RGB input. Scratch is float4.
RWStructuredBuffer<uint> frame : register(u0);
RWStructuredBuffer<float4> scratch : register(u1);
RWStructuredBuffer<uint> history : register(u2);
#ifdef __spirv__
[[vk::binding(3,0)]]
#endif
StructuredBuffer<uint> params : register(t0);
struct Config { int w, h, op, vertical; };
#ifdef __spirv__
[[vk::push_constant]] ConstantBuffer<Config> cfg;
#else
ConstantBuffer<Config> cfg : register(b0);
#endif
uint4 unpackPixel(uint p) { return (p >> uint4(0,8,16,24)) & 255u; }
uint packPixel(uint4 v) { return v.x | (v.y<<8) | (v.z<<16) | (v.w<<24); }
uint curve(uint c,uint v) {
    return (params[c*64+(v>>2)] >> ((v&3)*8)) & 255;
}
uint4 loadPixel(int index) {
    uint4 v=unpackPixel(frame[index]);
    if(params[256]!=0)
        v=uint4(curve(0,v.x),curve(1,v.y),curve(2,v.z),curve(3,v.w));
    return v;
}
groupshared float4 tile[8][96];
[numthreads(32,8,1)]
void main(uint3 id : SV_DispatchThreadID,uint3 tid : SV_GroupThreadID) {
    int x=id.x,y=id.y,w=cfg.w,h=cfg.h,r=params[257];
    bool straight=params[258]!=0;
    bool blur=cfg.op==3 || cfg.op==5;
    float4 sum=0;
    if(blur && cfg.vertical==0) {
        for(int i=tid.x;i<32+2*r;i+=32) {
            int sx=clamp(x-int(tid.x)+i-r,0,w-1);
            float4 v=loadPixel(min(y,h-1)*w+sx);
            if(straight) v.rgb*=v.a/255.0;
            tile[tid.y][i]=v;
        }
        GroupMemoryBarrierWithGroupSync();
        if(x>=w || y>=h) return;
        for(int j=-r;j<=r;++j)
            sum+=tile[tid.y][int(tid.x)+r+j]*asfloat(params[260+abs(j)]);
        scratch[y*w+x]=sum;
        return;
    }
    if(x>=w || y>=h) return;
    int pos=y*w+x;
    uint4 color;
    if(blur) {
        for(int j=-r;j<=r;++j)
            sum+=scratch[clamp(y+j,0,h-1)*w+x]*asfloat(params[260+abs(j)]);
        if(straight) sum.rgb*=sum.a>=0.5 ? 255.0/sum.a : 0.0;
        color=uint4(clamp(sum+0.5,0.0,255.0));
    } else color=loadPixel(pos);
    if(cfg.op==4 || cfg.op==5) {
        uint k=params[259];
        if(k<=256) color=((256-k)*color+k*unpackPixel(history[pos])+128)>>8;
        history[pos]=packPixel(color);
    }
    frame[pos]=packPixel(color);
}
