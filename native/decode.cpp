// D3D11VA -> NV12 plane SRVs -> separable blur -> temporal RGBA texture ring.
#include "frame_reader.hpp"
#include <d3dcompiler.h>
#include <cstdio>
#include <vector>
#include <memory>
using Microsoft::WRL::ComPtr;
using reader::require;
namespace {
const char shader[]=R"(
Texture2D<float> Y:register(t0);
Texture2D<float2> UV:register(t1);
Texture2D<float4> Temp:register(t2);
Texture2D<float4> Old:register(t3);
RWTexture2D<float4> Output:register(u0);
cbuffer Settings:register(b0){int w;int h;int weight;int reset;}
static const float k[4]={0.39905028,0.24203623,0.05400558,0.00443305};
float3 rgb(int2 p){
    float y=max(0.0,round(Y[p]*255)-16)*1.16438356;
    float2 uv=round(UV[p/2]*255)-128;
    return clamp(floor(y+float3(1.596027*uv.y,-0.391762*uv.x-0.812968*uv.y,2.017232*uv.x)+0.5),0,255);
}
[numthreads(16,16,1)]
void horizontal(uint3 id:SV_DispatchThreadID){
    int2 p=id.xy;
    if(p.x>=w||p.y>=h)return;
    float3 v=0;
    [unroll]for(int i=-3;i<=3;i++)v+=rgb(int2(clamp(p.x+i,0,w-1),p.y))*k[abs(i)];
    Output[p]=float4(v,255);
}
[numthreads(16,16,1)]
void vertical(uint3 id:SV_DispatchThreadID){
    int2 p=id.xy;
    if(p.x>=w||p.y>=h)return;
    float3 v=0;
    [unroll]for(int i=-3;i<=3;i++)v+=Temp[int2(p.x,clamp(p.y+i,0,h-1))].rgb*k[abs(i)];
    v=floor(v+0.5);
    if(!reset)v=floor((v*(256-weight)+round(Old[p].rgb*255)*weight+128)/256);
    Output[p]=float4(v/255,1);
}
)";
struct Surface{
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11ShaderResourceView> view;
    ComPtr<ID3D11UnorderedAccessView> target;
    ComPtr<ID3D11Query> event;
    int64_t pts;
};
void check(HRESULT hr){if(FAILED(hr))throw std::runtime_error("D3D11 resource or command failure");}
struct Stream {
    reader::Decoder decoder;
    ID3D11Device* dev=nullptr;
    ID3D11DeviceContext* ctx=nullptr;
    int w=0,h=0,blend=64;
    uint64_t sent=0,taken=0;
    std::vector<Surface> ring;
    Surface temp;
    ComPtr<ID3D11Texture2D> input,staging;
    ComPtr<ID3D11ShaderResourceView> y,uv;
    ComPtr<ID3D11ComputeShader> horizontal,vertical;
    ComPtr<ID3D11Buffer> params;
    void compile(const char* entry,ID3D11ComputeShader** dst){
        ComPtr<ID3DBlob> code,errors;
        if(FAILED(D3DCompile(shader,sizeof(shader)-1,nullptr,nullptr,nullptr,entry,"cs_5_0",
                             D3DCOMPILE_OPTIMIZATION_LEVEL3,0,&code,&errors)))
            throw std::runtime_error(errors?(const char*)errors->GetBufferPointer():"shader error");
        check(dev->CreateComputeShader(code->GetBufferPointer(),code->GetBufferSize(),nullptr,dst));
    }
    void make(Surface& s,DXGI_FORMAT format){
        D3D11_TEXTURE2D_DESC d={};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=format;d.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
        check(dev->CreateTexture2D(&d,nullptr,&s.texture));
        check(dev->CreateShaderResourceView(s.texture.Get(),nullptr,&s.view));
        check(dev->CreateUnorderedAccessView(s.texture.Get(),nullptr,&s.target));
        D3D11_QUERY_DESC q={D3D11_QUERY_EVENT,0};
        check(dev->CreateQuery(&q,&s.event));
    }
    void init(const char* path,int capacity,int weight){
        require(capacity>=2&&capacity<=16&&weight>=0&&weight<256,"invalid queue");
        decoder.open(path,true);
        auto hw=(AVD3D11VADeviceContext*)((AVHWDeviceContext*)decoder.device->data)->hwctx;
        dev=hw->device;ctx=hw->device_context;
        w=decoder.codec->width;h=decoder.codec->height;blend=weight;
        require(w>0&&h>0&&w<=16384&&h<=16384&&!(w%2)&&!(h%2),"expected even frame dimensions");
        ring.resize(capacity);
        for(auto& s:ring)make(s,DXGI_FORMAT_R8G8B8A8_UNORM);
        make(temp,DXGI_FORMAT_R32G32B32A32_FLOAT);
        D3D11_TEXTURE2D_DESC d={};
        d.Width=w;d.Height=h;d.MipLevels=d.ArraySize=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_NV12;d.BindFlags=D3D11_BIND_SHADER_RESOURCE;
        check(dev->CreateTexture2D(&d,nullptr,&input));
        D3D11_SHADER_RESOURCE_VIEW_DESC v={};
        v.ViewDimension=D3D11_SRV_DIMENSION_TEXTURE2D;v.Texture2D.MipLevels=1;
        v.Format=DXGI_FORMAT_R8_UNORM;
        check(dev->CreateShaderResourceView(input.Get(),&v,&y));
        v.Format=DXGI_FORMAT_R8G8_UNORM;
        check(dev->CreateShaderResourceView(input.Get(),&v,&uv));
        D3D11_BUFFER_DESC b={};
        b.ByteWidth=16;b.BindFlags=D3D11_BIND_CONSTANT_BUFFER;
        check(dev->CreateBuffer(&b,nullptr,&params));
        compile("horizontal",horizontal.GetAddressOf());
        compile("vertical",vertical.GetAddressOf());
    }
    void pass(ID3D11ComputeShader* cs,Surface& s,ID3D11ShaderResourceView** views){
        ctx->CSSetShader(cs,nullptr,0);
        ctx->CSSetConstantBuffers(0,1,params.GetAddressOf());
        ctx->CSSetShaderResources(0,4,views);
        ctx->CSSetUnorderedAccessViews(0,1,s.target.GetAddressOf(),nullptr);
        ctx->Dispatch((w+15)/16,(h+15)/16,1);
        ID3D11ShaderResourceView* none[4]={};
        ID3D11UnorderedAccessView* empty=nullptr;
        ctx->CSSetShaderResources(0,4,none);
        ctx->CSSetUnorderedAccessViews(0,1,&empty,nullptr);
    }
    int submit(bool cut){
        if(sent-taken==ring.size())return 2;
        if(!decoder.next())return 0;
        auto f=decoder.frame;
        require(f->format==AV_PIX_FMT_D3D11 && f->width==w && f->height==h,"unexpected frame format");
        require(f->color_range!=AVCOL_RANGE_JPEG &&
            (f->colorspace==AVCOL_SPC_UNSPECIFIED || f->colorspace==AVCOL_SPC_BT470BG ||
             f->colorspace==AVCOL_SPC_SMPTE170M),"requires limited-range BT.601 or unspecified color");
        auto surface=(ID3D11Texture2D*)f->data[0];
        D3D11_TEXTURE2D_DESC d;surface->GetDesc(&d);
        require(d.Format==DXGI_FORMAT_NV12,"requires NV12");
        D3D11_BOX box={0,0,0,UINT(w),UINT(h),1};
        ctx->CopySubresourceRegion(input.Get(),0,0,0,0,surface,UINT(uintptr_t(f->data[1])),&box);
        int settings[]={w,h,blend,cut||!sent};
        ctx->UpdateSubresource(params.Get(),0,nullptr,settings,0,0);
        auto& dst=ring[sent%ring.size()];
        auto& old=ring[(sent+ring.size()-1)%ring.size()];
        ID3D11ShaderResourceView* a[]={y.Get(),uv.Get(),nullptr,nullptr};
        ID3D11ShaderResourceView* b[]={nullptr,nullptr,temp.view.Get(),old.view.Get()};
        pass(horizontal.Get(),temp,a);pass(vertical.Get(),dst,b);
        dst.pts=f->best_effort_timestamp;
        ctx->End(dst.event.Get());ctx->Flush();
        sent++;
        return 1;
    }
    void read(unsigned char* dst){
        auto& s=ring[taken%ring.size()];
        if(!staging){
            D3D11_TEXTURE2D_DESC d;s.texture->GetDesc(&d);
            d.BindFlags=0;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
            check(dev->CreateTexture2D(&d,nullptr,&staging));
        }
        ctx->CopyResource(staging.Get(),s.texture.Get());
        D3D11_MAPPED_SUBRESOURCE map;
        check(ctx->Map(staging.Get(),0,D3D11_MAP_READ,0,&map));
        for(int j=0;j<h;j++)memcpy(dst+j*w*4,(unsigned char*)map.pData+size_t(j)*map.RowPitch,w*4);
        ctx->Unmap(staging.Get(),0);
    }
};
}
#define API extern "C" __declspec(dllexport)
API void* kiri_decode_open(const char* path,int capacity,int weight,int* info,char* error){
    try{
        auto s=std::make_unique<Stream>();
        s->init(path,capacity,weight);
        info[0]=s->w;info[1]=s->h;
        auto time=s->decoder.file->streams[s->decoder.stream]->time_base;
        info[2]=time.num;info[3]=time.den;
        return s.release();
    }catch(const std::exception& e){snprintf(error,512,"%s",e.what());return nullptr;}
}
API void kiri_decode_close(Stream* s){delete s;}
API int kiri_decode_submit(Stream* s,int cut,char* error){
    try{return s->submit(cut);}
    catch(const std::exception& e){snprintf(error,512,"%s",e.what());return -1;}
}
// 0 = empty, 1 = ready, 2 = pending. Borrowed texture until dequeue.
API int kiri_decode_front(Stream* s,void** texture,int64_t* pts,int wait){
    if(s->taken==s->sent)return 0;
    auto& item=s->ring[s->taken%s->ring.size()];
    HRESULT hr;
    do{
        hr=s->ctx->GetData(item.event.Get(),nullptr,0,0);
        if(FAILED(hr))return -1;
        if(hr==S_FALSE && wait)SwitchToThread();
    }while(wait && hr==S_FALSE);
    if(hr==S_FALSE)return 2;
    *texture=item.texture.Get();*pts=item.pts;
    return 1;
}
API int kiri_decode_pop(Stream* s,unsigned char* dst){
    if(s->taken==s->sent)return -1;
    try{if(dst)s->read(dst);s->taken++;return 0;}
    catch(...){return -1;}
}
