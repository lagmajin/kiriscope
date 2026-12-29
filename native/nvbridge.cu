// NVDEC surfaces -> CUDA texture writes -> D3D11. No host pixel staging.
#define NOMINMAX
#include <windows.h>
#include <d3d11.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <cuda.h>
#include <ffnvcodec/nvEncodeAPI.h>
#include <cuda_runtime.h>
#include <cuda_d3d11_interop.h>
#include <ffnvcodec/dynlink_nvcuvid.h>
extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/bsf.h>
}
#include <deque>
#include <memory>
#include <cstdio>
#include <stdexcept>
#include <cstring>
using Microsoft::WRL::ComPtr;
namespace {
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void check(cudaError_t status){require(status==cudaSuccess,cudaGetErrorString(status));}
struct Metadata {
    int width,height,bits,primaries,transfer,matrix,full,pitch;
    int64_t pts;
    void* luma;
    void* texture;
};
__device__ float linear(float x,int type){
    x=fminf(1.f,fmaxf(0.f,x));
    if(type==16){
        // ST 2084 normalized to 10000 cd/m².
        float p=powf(x,32.f/2523.f);
        return powf(fmaxf(0.f,p-3424.f/4096.f)/(2413.f/128.f-2392.f/128.f*p),16384.f/2610.f);
    }
    if(type==18)return x<=.5f?x*x/3.f:(expf((x-.55991073f)/.17883277f)+.28466892f)/12.f;
    if(type==8)return x;
    if(type==13)return x<=.04045f?x/12.92f:powf((x+.055f)/1.055f,2.4f);
    return x<.081f?x/4.5f:powf((x+.099f)/1.099f,1.f/.45f);
}
#include "color_manage.cuh"
template<class Sample>
__device__ float4 videoPixel(Metadata m,int x,int y,DisplayConfig config,const float3* cube,int edge){
    auto p=(const unsigned char*)m.luma;
    auto yy=(const Sample*)(p+size_t(y)*m.pitch);
    auto uv=(const Sample*)(p+size_t(m.height+y/2)*m.pitch);
    int shift=sizeof(Sample)==2?6:0;
    int scale=m.bits==10?4:1,range=(1<<m.bits)-1;
    float Y=float((yy[x]>>shift)-(m.full?0:16*scale))/(m.full?range:219*scale);
    float U=float((uv[x&~1]>>shift)-128*scale)/(m.full?range:224*scale);
    float V=float((uv[x|1]>>shift)-128*scale)/(m.full?range:224*scale);
    float kr=m.matrix==9?.2627f:m.matrix==1?.2126f:.299f;
    float kb=m.matrix==9?.0593f:m.matrix==1?.0722f:.114f;
    float r=Y+2*(1-kr)*V,b=Y+2*(1-kb)*U,g=(Y-kr*r-kb*b)/(1-kr-kb);
    float4 v=make_float4(linear(r,m.transfer),linear(g,m.transfer),linear(b,m.transfer),1);
    return applyCube(displayRGB(v,m,config),cube,edge);
}
template<class Sample>
__global__ void convertFrame(Metadata m,cudaSurfaceObject_t target,DisplayConfig config,const float3* cube,int edge){
    int x=blockIdx.x*blockDim.x+threadIdx.x,y=blockIdx.y*blockDim.y+threadIdx.y;
    if(x>=m.width||y>=m.height)return;
    surf2Dwrite(videoPixel<Sample>(m,x,y,config,cube,edge),target,x*sizeof(float4),y);
}
#include "nvtexture12.cuh"
struct Bridge {
    DisplayConfig color; float3* cube=nullptr; int edge=0;
    bool dx12=false,direct=false;
    Shared12 shared;
    HMODULE lib=nullptr;
    tcuvidCreateDecoder* create=nullptr;
    tcuvidDestroyDecoder* destroy=nullptr;
    tcuvidDecodePicture* decode=nullptr;
    tcuvidCreateVideoParser* createParser=nullptr;
    tcuvidDestroyVideoParser* destroyParser=nullptr;
    tcuvidParseVideoData* parse=nullptr;
    tcuvidMapVideoFrame64* map=nullptr;
    tcuvidUnmapVideoFrame64* unmap=nullptr;
    CUvideoparser parser=nullptr;
    CUvideodecoder decoder=nullptr;
    AVFormatContext* input=nullptr;
    AVBSFContext* filter=nullptr;
    AVPacket* packet=nullptr;
    int stream=-1;
    bool drained=false,ended=false;
    std::deque<CUVIDPARSERDISPINFO> pending;
    ComPtr<ID3D11Device> device;
    ComPtr<ID3D11Texture2D> texture;
    ComPtr<ID3D11DeviceContext> context;
    cudaGraphicsResource_t resource=nullptr;
    Metadata meta{};
    const char* problem=nullptr;
    unsigned surfaces=0;
    ~Bridge(){if(direct && meta.luma)cudaStreamSynchronize(0);if(cube)cudaFree(cube);
        if(meta.luma)unmap(decoder,(CUdeviceptr)meta.luma);
        if(resource)cudaGraphicsUnregisterResource(resource);
        if(parser)destroyParser(parser);
        if(decoder)destroy(decoder);
        av_packet_free(&packet);av_bsf_free(&filter);avformat_close_input(&input);
        if(lib)FreeLibrary(lib);
    }
    template<class F>void load(F& fn,const char* name){
        fn=reinterpret_cast<F>(GetProcAddress(lib,name));require(fn!=nullptr,name);
    }
    static int CUDAAPI sequence(void* ptr,CUVIDEOFORMAT* f){
        auto& s=*(Bridge*)ptr;
        int w=f->display_area.right-f->display_area.left,h=f->display_area.bottom-f->display_area.top;
        if(w<2||h<2||w>8192||h>8192||w%2||h%2||!f->progressive_sequence||
            f->chroma_format!=cudaVideoChromaFormat_420||
            (f->bit_depth_luma_minus8!=0&&f->bit_depth_luma_minus8!=2)){
            s.problem="Expected progressive 8/10 bit 4:2:0";return 0;
        }
        if(s.decoder && (w!=s.meta.width||h!=s.meta.height||s.meta.bits!=8+f->bit_depth_luma_minus8)){
            s.problem="Midstream format change";return 0;
        }
        auto info=f->video_signal_description;
        s.meta.primaries=info.color_primaries;s.meta.transfer=info.transfer_characteristics;
        s.meta.matrix=info.matrix_coefficients;s.meta.full=info.video_full_range_flag;
        if(s.meta.matrix!=1 && s.meta.matrix!=2 && s.meta.matrix!=5 && s.meta.matrix!=6 && s.meta.matrix!=9){
            s.problem="Unsupported YUV matrix";return 0;
        }
        if(s.meta.transfer!=1&&s.meta.transfer!=2&&s.meta.transfer!=6&&s.meta.transfer!=8&&
           s.meta.transfer!=13&&s.meta.transfer!=14&&s.meta.transfer!=15&&s.meta.transfer!=16&&s.meta.transfer!=18){
            s.problem="Unsupported transfer";return 0;
        }
        if(s.decoder)return s.surfaces;
        s.meta.width=w;s.meta.height=h;s.meta.bits=8+f->bit_depth_luma_minus8;
        CUVIDDECODECREATEINFO ci{};
        ci.CodecType=f->codec;ci.ChromaFormat=f->chroma_format;
        ci.ulWidth=f->coded_width;ci.ulHeight=f->coded_height;
        ci.ulTargetWidth=w;ci.ulTargetHeight=h;
        ci.display_area.left=short(f->display_area.left);ci.display_area.right=short(f->display_area.right);
        ci.display_area.top=short(f->display_area.top);ci.display_area.bottom=short(f->display_area.bottom);
        ci.bitDepthMinus8=f->bit_depth_luma_minus8;
        ci.OutputFormat=ci.bitDepthMinus8?cudaVideoSurfaceFormat_P016:cudaVideoSurfaceFormat_NV12;
        ci.DeinterlaceMode=cudaVideoDeinterlaceMode_Weave;
        ci.ulNumOutputSurfaces=2;
        ci.ulNumDecodeSurfaces=s.surfaces=f->min_num_decode_surfaces;
        if(s.create(&s.decoder,&ci)!=CUDA_SUCCESS){s.problem="NVDEC creation failed";return 0;}
        return s.surfaces;
    }
    static int CUDAAPI picture(void* ptr,CUVIDPICPARAMS* p){
        auto& s=*(Bridge*)ptr;
        return s.decode(s.decoder,p)==CUDA_SUCCESS;
    }
    static int CUDAAPI display(void* ptr,CUVIDPARSERDISPINFO* p){
        try{if(p)((Bridge*)ptr)->pending.push_back(*p);return 1;}catch(...){return 0;}
    }
    void init(const char* path){
        check(cudaFree(nullptr));
        lib=LoadLibraryExW(L"nvcuvid.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        require(lib,"nvcuvid.dll missing");
        load(create,"cuvidCreateDecoder");load(destroy,"cuvidDestroyDecoder");load(decode,"cuvidDecodePicture");
        load(createParser,"cuvidCreateVideoParser");load(destroyParser,"cuvidDestroyVideoParser");load(parse,"cuvidParseVideoData");
        load(map,"cuvidMapVideoFrame64");load(unmap,"cuvidUnmapVideoFrame64");
        require(avformat_open_input(&input,path,nullptr,nullptr)>=0&&avformat_find_stream_info(input,nullptr)>=0,"Invalid video");
        stream=av_find_best_stream(input,AVMEDIA_TYPE_VIDEO,-1,-1,nullptr,0);
        require(stream>=0,"No video stream");
        auto v=input->streams[stream];
        bool hevc=v->codecpar->codec_id==AV_CODEC_ID_HEVC;
        require(hevc||v->codecpar->codec_id==AV_CODEC_ID_H264,"Expected H264 or HEVC");
        auto bsf=av_bsf_get_by_name(hevc?"hevc_mp4toannexb":"h264_mp4toannexb");
        require(bsf&&av_bsf_alloc(bsf,&filter)>=0&&avcodec_parameters_copy(filter->par_in,v->codecpar)>=0,"Bitstream setup");
        filter->time_base_in=v->time_base;
        require(av_bsf_init(filter)>=0,"Invalid bitstream");
        packet=av_packet_alloc();require(packet,"Packet allocation");
        CUVIDPARSERPARAMS cp{};
        cp.CodecType=hevc?cudaVideoCodec_HEVC:cudaVideoCodec_H264;
        cp.ulMaxNumDecodeSurfaces=1;cp.ulMaxDisplayDelay=1;cp.ulClockRate=1000000;
        cp.pUserData=this;cp.pfnSequenceCallback=sequence;cp.pfnDecodePicture=picture;cp.pfnDisplayPicture=display;
        require(createParser(&parser,&cp)==CUDA_SUCCESS,"Parser creation");
    }
    void interop(){
        if(resource||shared.surface)return;
        ComPtr<IDXGIFactory1> factory;
        require(SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))),"DXGI unavailable");
        int ordinal;check(cudaGetDevice(&ordinal));
        for(unsigned i=0;;i++){
            ComPtr<IDXGIAdapter1> a;
            require(SUCCEEDED(factory->EnumAdapters1(i,&a)),"No matching D3D11 adapter");
            int id=-1;
            if(cudaD3D11GetDevice(&id,a.Get())!=cudaSuccess){cudaGetLastError();continue;}
            if(id!=ordinal)continue;
            if(dx12){shared.init(a.Get(),meta.width,meta.height);return;}
            require(SUCCEEDED(D3D11CreateDevice(a.Get(),D3D_DRIVER_TYPE_UNKNOWN,nullptr,0,nullptr,0,
                D3D11_SDK_VERSION,&device,nullptr,&context)),"D3D11 device creation");
            break;
        }
        D3D11_TEXTURE2D_DESC d{};
        d.Width=meta.width;d.Height=meta.height;d.ArraySize=d.MipLevels=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;
        d.BindFlags=D3D11_BIND_SHADER_RESOURCE|D3D11_BIND_UNORDERED_ACCESS;
        require(SUCCEEDED(device->CreateTexture2D(&d,nullptr,&texture)),"D3D11 texture creation");
        check(cudaGraphicsD3D11RegisterResource(&resource,texture.Get(),cudaGraphicsRegisterFlagsSurfaceLoadStore));
    }
    void releaseFrame(){
        if(meta.luma){
            if(direct)check(cudaStreamSynchronize(0));
            require(unmap(decoder,(CUdeviceptr)meta.luma)==CUDA_SUCCESS,"unmap failed");
            meta.luma=nullptr;
        }
    }
    bool next(){
        // In encode-only mode CPU demux may run while CUDA is still reading
        // the previous surface. Release before parser callbacks or remapping.
        if(!direct)releaseFrame();
        while(pending.empty()&&!ended){
            CUVIDSOURCEDATAPACKET in{};
            int rc=av_bsf_receive_packet(filter,packet);
            if(rc==AVERROR(EAGAIN)){
                require(!drained,"BSF drain failure");
                rc=av_read_frame(input,packet);
                if(rc==AVERROR_EOF){
                    drained=true;require(av_bsf_send_packet(filter,nullptr)>=0,"BSF flush");continue;
                }
                require(rc>=0,"Demux failed");
                if(packet->stream_index==stream)require(av_bsf_send_packet(filter,packet)>=0,"BSF packet failure");
                av_packet_unref(packet);continue;
            }
            if(rc==AVERROR_EOF){in.flags=CUVID_PKT_ENDOFSTREAM;ended=true;}
            else{
                require(rc>=0,"BSF output failure");
                in.payload=packet->data;in.payload_size=packet->size;
                if(packet->pts!=AV_NOPTS_VALUE){
                    in.flags=CUVID_PKT_TIMESTAMP;
                    in.timestamp=av_rescale_q(packet->pts,filter->time_base_out,AVRational{1,1000000});
                }
            }
            releaseFrame();
            auto status=parse(parser,&in);
            av_packet_unref(packet);
            require(status==CUDA_SUCCESS,problem?problem:"NVDEC parse failed");
        }
        releaseFrame();
        if(pending.empty())return false;
        if(!direct)interop();
        auto pic=pending.front();pending.pop_front();
        CUVIDPROCPARAMS p{};p.progressive_frame=1;
        CUdeviceptr raw=0;unsigned pitch=0;
        require(map(decoder,pic.picture_index,&raw,&pitch,&p)==CUDA_SUCCESS,"NVDEC map failed");
        meta.pitch=int(pitch);meta.pts=pic.timestamp;meta.luma=(void*)raw;meta.texture=direct?nullptr:dx12?(void*)shared.texture.Get():(void*)texture.Get();
        if(!direct)render();
        return true;
    }
    void render(){
        require(meta.luma,"No current frame");
        require(!color.mode||meta.primaries==1||meta.primaries==2||meta.primaries==9||meta.primaries==12,"Unsupported color primaries");
        if(dx12){launch(shared.surface);return;}
        check(cudaGraphicsMapResources(1,&resource));
        cudaSurfaceObject_t surf=0;
        try{
            cudaResourceDesc desc{};desc.resType=cudaResourceTypeArray;
            check(cudaGraphicsSubResourceGetMappedArray(&desc.res.array.array,resource,0,0));
            check(cudaCreateSurfaceObject(&surf,&desc));
            launch(surf);
            check(cudaDestroySurfaceObject(surf));surf=0;
        }catch(...){if(surf)cudaDestroySurfaceObject(surf);cudaGraphicsUnmapResources(1,&resource);throw;}
        check(cudaGraphicsUnmapResources(1,&resource));
    }
    void launch(cudaSurfaceObject_t surf){
        dim3 grid((meta.width+15)/16,(meta.height+15)/16);
        if(meta.bits==10)convertFrame<unsigned short><<<grid,dim3(16,16)>>>(meta,surf,color,cube,edge);
        else convertFrame<unsigned char><<<grid,dim3(16,16)>>>(meta,surf,color,cube,edge);
        check(cudaGetLastError());check(cudaStreamSynchronize(0));
    }
    void download(float* dst){
        if(dx12){shared.read(dst);return;}
        D3D11_TEXTURE2D_DESC d;texture->GetDesc(&d);
        d.BindFlags=0;d.Usage=D3D11_USAGE_STAGING;d.CPUAccessFlags=D3D11_CPU_ACCESS_READ;
        ComPtr<ID3D11Texture2D> host;
        require(SUCCEEDED(device->CreateTexture2D(&d,nullptr,&host)),"Staging failure");
        context->CopyResource(host.Get(),texture.Get());
        D3D11_MAPPED_SUBRESOURCE m;
        require(SUCCEEDED(context->Map(host.Get(),0,D3D11_MAP_READ,0,&m)),"Map failure");
        for(int j=0;j<meta.height;j++)memcpy(dst+4*j*meta.width,(char*)m.pData+size_t(j)*m.RowPitch,16*meta.width);
        context->Unmap(host.Get(),0);
    }
};
}
#define API extern "C" __declspec(dllexport)
API void* kiri_nv_open(const char* path,int dx12,char* error){
    try{auto s=std::make_unique<Bridge>();s->dx12=dx12!=0;s->direct=dx12==2;s->init(path);return s.release();}
    catch(const std::exception& e){snprintf(error,512,"%s",e.what());return nullptr;}
}
API int kiri_nv_next(Bridge* s,Metadata* info,char* error){
    try{if(!s->next())return 0;*info=s->meta;return 1;}
    catch(const std::exception& e){snprintf(error,512,"%s",e.what());return -1;}
}
API int kiri_nv_read(Bridge* s,float* dst){
    try{if(s->direct||!s->meta.luma)return -1;s->download(dst);return 0;}catch(...){return -1;}
}
API int kiri_nv_render(Bridge* s){
    try{if(s->direct)return -1;s->render();return 0;}catch(...){return -1;}
}
API void kiri_nv_close(Bridge* s){delete s;}
API int kiri_nv_color(Bridge* s,int mode,float white,float peak,float exposure){
    if(!s||mode<0||mode>3||!(white>=1&&white<=peak&&peak<=10000&&exposure>=-16&&exposure<=16))return -1;
    s->color={mode,white,peak,exposure};
    return 0;
}
#include "nvencode.cuh"

static int uploadCube(Bridge* s,const float* host,int edge,bool adaptive){
    if(!s||edge<0||edge==1||edge>129||(edge && !host))return -1;
    float3* next=nullptr;
    if(edge){
        size_t bytes=sizeof(float3)*edge*edge*edge+(adaptive?387*sizeof(float):0);
        if(cudaMalloc(&next,bytes)!=cudaSuccess)return -1;
        if(cudaMemcpy(next,host,bytes,cudaMemcpyHostToDevice)!=cudaSuccess){cudaFree(next);return -1;}
    }
    if(s->cube)cudaFree(s->cube);
    s->cube=next;s->edge=adaptive?-edge:edge;return 0;
}

API int kiri_nv_cube(Bridge* s,const float* host,int edge){
    return uploadCube(s,host,edge,false);
}
API int kiri_nv_adaptive(Bridge* s,const float* host,int edge){
    return uploadCube(s,host,edge,true);
}
