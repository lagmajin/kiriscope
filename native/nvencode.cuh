// Main10 Annex B low-delay encoder, with one CUDA P010 surface.
#include <vector>
#include <future>
#include <mutex>
#include <condition_variable>
namespace {
__device__ float encodeHdr(float x,int transfer){
    x=unit(x);
    if(transfer==18)return x<=1.f/12?sqrtf(3*x):.17883277f*logf(12*x-.28466892f)+.55991073f;
    float p=powf(x,2610.f/16384);
    return powf((3424.f+2413.f*32*p)/(4096.f+2392.f*32*p),2523.f/32);
}
template<bool DirectPQ=false>
__global__ void pack420(cudaSurfaceObject_t image,unsigned short* out,int stride,int w,int h,int transfer,
                        Metadata meta,DisplayConfig config,const float3* cube,int edge){
    int x=2*(blockIdx.x*blockDim.x+threadIdx.x),y=2*(blockIdx.y*blockDim.y+threadIdx.y);
    if(x>=w||y>=h)return;
    if constexpr(DirectPQ){
        image=0;meta.bits=10;meta.matrix=9;meta.full=0;meta.transfer=transfer=16;
        config.mode=0;cube=nullptr;edge=0;
    }
    float kr=transfer==1?.2126f:.2627f,kb=transfer==1?.0722f:.0593f;
    float cb=0,cr=0;
    #pragma unroll
    for(int j=0;j<2;j++)for(int i=0;i<2;i++){
        float4 v;
        if(image)v=surf2Dread<float4>(image,(x+i)*sizeof(float4),y+j);
        else if(meta.bits==10)v=videoPixel<unsigned short>(meta,x+i,y+j,config,cube,edge);
        else v=videoPixel<unsigned char>(meta,x+i,y+j,config,cube,edge);
        if(transfer!=1){
            v.x=encodeHdr(v.x,transfer);v.y=encodeHdr(v.y,transfer);v.z=encodeHdr(v.z,transfer);
        }
        float l=kr*v.x+(1-kr-kb)*v.y+kb*v.z;
        cb+=(v.z-l)/(2*(1-kb));cr+=(v.x-l)/(2*(1-kr));
        out[(y+j)*stride+x+i]=__float2uint_rn(64+876*unit(l))<<6;
    }
    auto uv=out+(h+y/2)*stride+x;
    uv[0]=__float2uint_rn(512+224*cb)<<6;
    uv[1]=__float2uint_rn(512+224*cr)<<6;
}
struct Hevc {
    HMODULE lib=nullptr;
    NV_ENCODE_API_FUNCTION_LIST api{};
    void* session=nullptr;
    struct Slot {
        NV_ENC_REGISTERED_PTR registered=nullptr;
        unsigned short* pixels=nullptr;
        size_t pitch=0;
        cudaEvent_t packed=nullptr;
        bool deferred=false;
        std::vector<unsigned char> bytes;
        NV_ENC_OUTPUT_PTR stream=nullptr;
        NV_ENC_INPUT_PTR mapped=nullptr;
    } slots[3];
    std::mutex mutex;
    std::condition_variable ready;
    std::exception_ptr failure;
    bool stopping=false;
    HANDLE sink=nullptr;
    uint64_t sent=0,done=0,taken=0;
    int capacity=1;
    int width=0,height=0,transfer=0;
    uint64_t count=0;
    bool finished=false;
    std::vector<unsigned char> packet;
    CUcontext device=nullptr;
    std::future<void> pending;
    ~Hevc(){
        stop();
        if(sink)CloseHandle(sink);
        for(auto& slot:slots)if(slot.packed){
            cudaEventSynchronize(slot.packed);
            cudaEventDestroy(slot.packed);
        }
        for(auto& slot:slots){
            if(slot.mapped)api.nvEncUnmapInputResource(session,slot.mapped);
            if(slot.stream)api.nvEncDestroyBitstreamBuffer(session,slot.stream);
        }
        for(auto& slot:slots)if(slot.registered)api.nvEncUnregisterResource(session,slot.registered);
        if(session)api.nvEncDestroyEncoder(session);
        for(auto& slot:slots)if(slot.pixels)cudaFree(slot.pixels);
        if(lib)FreeLibrary(lib);
    }
    void ok(NVENCSTATUS status,const char* what){
        if(status!=NV_ENC_SUCCESS){
            char msg[256];
            snprintf(msg,sizeof(msg),"%s (NVENC %d)",what,int(status));
            throw std::runtime_error(msg);
        }
    }
    static int profile(Bridge* s){
        require(s&&s->meta.luma,"Decode a frame before starting the encoder");
        if(s->color.mode==2)return 1;
        require(s->color.mode==0 && s->meta.primaries==9 && (s->meta.transfer==16||s->meta.transfer==18),
            "Select Rec.709 output or BT.2020 PQ/HLG source-linear output");
        return s->meta.transfer;
    }
    void init(Bridge* s,int fpsNum,int fpsDen,int qp,bool fast=false){
        require(fpsNum>0&&fpsDen>0&&qp>=0&&qp<=51,"Invalid encoder options");
        width=s->meta.width;height=s->meta.height;transfer=profile(s);
        lib=LoadLibraryExW(L"nvEncodeAPI64.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
        require(lib,"NVENC unavailable");
        auto create=reinterpret_cast<decltype(&NvEncodeAPICreateInstance)>(GetProcAddress(lib,"NvEncodeAPICreateInstance"));
        require(create,"NVENC API unavailable");
        api.version=NV_ENCODE_API_FUNCTION_LIST_VER;
        ok(create(&api),"Create API");
        CUcontext context=nullptr;
        require(cuCtxGetCurrent(&context)==CUDA_SUCCESS && context,"CUDA context unavailable");
        NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS open{};
        open.version=NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER;
        open.apiVersion=NVENCAPI_VERSION;device=context;open.device=context;open.deviceType=NV_ENC_DEVICE_TYPE_CUDA;
        ok(api.nvEncOpenEncodeSessionEx(&open,&session),"Open session");
        NV_ENC_INITIALIZE_PARAMS config{};
        config.version=NV_ENC_INITIALIZE_PARAMS_VER;
        config.encodeGUID=NV_ENC_CODEC_HEVC_GUID;config.presetGUID=fast?NV_ENC_PRESET_P1_GUID:NV_ENC_PRESET_P3_GUID;
        config.tuningInfo=NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY;
        NV_ENC_PRESET_CONFIG preset{};
        preset.version=NV_ENC_PRESET_CONFIG_VER;preset.presetCfg.version=NV_ENC_CONFIG_VER;
        ok(api.nvEncGetEncodePresetConfigEx(session,config.encodeGUID,config.presetGUID,config.tuningInfo,&preset),"Get HEVC preset");
        auto& cfg=preset.presetCfg;
        config.encodeWidth=config.darWidth=width;config.encodeHeight=config.darHeight=height;
        config.frameRateNum=fpsNum;config.frameRateDen=fpsDen;
        config.enablePTD=1;config.encodeConfig=&cfg;
        cfg.profileGUID=NV_ENC_HEVC_PROFILE_MAIN10_GUID;
        cfg.frameIntervalP=1;cfg.gopLength=60;
        auto& rc=cfg.rcParams;
        rc.rateControlMode=NV_ENC_PARAMS_RC_CONSTQP;
        rc.constQP.qpInterP=rc.constQP.qpInterB=rc.constQP.qpIntra=qp;
        rc.enableLookahead=0;rc.lookaheadDepth=0;rc.zeroReorderDelay=1;
        auto& hevc=cfg.encodeCodecConfig.hevcConfig;
        hevc.inputBitDepth=hevc.outputBitDepth=NV_ENC_BIT_DEPTH_10;
        hevc.chromaFormatIDC=1;hevc.repeatSPSPPS=1;hevc.idrPeriod=60;
        auto& vui=hevc.hevcVUIParameters;
        vui.videoSignalTypePresentFlag=vui.colourDescriptionPresentFlag=1;
        vui.videoFullRangeFlag=0;vui.videoFormat=NV_ENC_VUI_VIDEO_FORMAT(5);
        vui.colourPrimaries=transfer==1?NV_ENC_VUI_COLOR_PRIMARIES_BT709:NV_ENC_VUI_COLOR_PRIMARIES_BT2020;
        vui.transferCharacteristics=NV_ENC_VUI_TRANSFER_CHARACTERISTIC(transfer);
        vui.colourMatrix=transfer==1?NV_ENC_VUI_MATRIX_COEFFS_BT709:NV_ENC_VUI_MATRIX_COEFFS_BT2020_NCL;
        ok(api.nvEncInitializeEncoder(session,&config),"Initialize Main10");
        allocate(slots[0]);
    }
    void allocate(Slot& slot){
        NV_ENC_CREATE_BITSTREAM_BUFFER buf{};buf.version=NV_ENC_CREATE_BITSTREAM_BUFFER_VER;
        ok(api.nvEncCreateBitstreamBuffer(session,&buf),"Create bitstream buffer");slot.stream=buf.bitstreamBuffer;
        check(cudaEventCreateWithFlags(&slot.packed,cudaEventDisableTiming));
        check(cudaMallocPitch(&slot.pixels,&slot.pitch,width*2,height*3/2));
        NV_ENC_REGISTER_RESOURCE reg{};reg.version=NV_ENC_REGISTER_RESOURCE_VER;
        reg.resourceType=NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR;
        reg.width=width;reg.height=height;reg.pitch=unsigned(slot.pitch);reg.resourceToRegister=slot.pixels;
        reg.bufferFormat=NV_ENC_BUFFER_FORMAT_YUV420_10BIT;reg.bufferUsage=NV_ENC_INPUT_IMAGE;
        ok(api.nvEncRegisterResource(session,&reg),"Register CUDA P010");
        slot.registered=reg.registeredResource;
    }
    void configure(int n){
        require(n>=1 && n<=3 && !sent && !count && capacity==1,"Invalid buffer count");
        for(int i=1;i<n;i++)allocate(slots[i]);
        capacity=n;
    }
    void stop(){
        if(!pending.valid())return;
        {std::lock_guard<std::mutex> guard(mutex);stopping=true;}
        ready.notify_all();pending.wait();
    }
    void worker(){
        try{
            require(cuCtxPushCurrent(device)==CUDA_SUCCESS,"Cannot attach encoder context");
            struct Pop{~Pop(){CUcontext c;cuCtxPopCurrent(&c);}} pop;
            std::unique_lock<std::mutex> lock(mutex);
            uint64_t issued=0;
            for(;;){
                ready.wait(lock,[&]{return stopping || done<sent;});
                if(done==sent)return;
                // Submit ready frames before blocking on the oldest bitstream.
                while(issued<sent){
                    auto& next=slots[issued%capacity];
                    lock.unlock();issue(next);lock.lock();++issued;
                }
                auto& slot=slots[done%capacity];
                lock.unlock();
                retrieve(slot);
                lock.lock();++done;ready.notify_all();
            }
        }catch(...){
            std::lock_guard<std::mutex> guard(mutex);
            failure=std::current_exception();ready.notify_all();
        }
    }
    void collect(){
        std::unique_lock<std::mutex> lock(mutex);
        require(taken<sent,"No queued frame");
        ready.wait(lock,[&]{return failure || taken<done;});
        if(failure)std::rethrow_exception(failure);
        packet.swap(slots[taken++%capacity].bytes);
    }
    using Copy420=int (*)(const void*,int,void*,int,int,int);
    void submit(Bridge* s,bool background=false,bool defer=false,bool preserve=false,Copy420 copy=nullptr){
        require(sent-taken<uint64_t(capacity) && (background || sent==taken),"Collect pending packet first");
        auto& slot=slots[sent%capacity];
        require(!finished && s->dx12 && profile(s)==transfer && width==s->meta.width && height==s->meta.height,"Changed frame format");
        if(s->direct)require(!s->color.mode||s->meta.primaries==1||s->meta.primaries==2||s->meta.primaries==9||s->meta.primaries==12,"Unsupported color primaries");
        if(preserve){
            require(s->direct && !s->color.mode && !s->cube && s->meta.bits==10 &&
                    !s->meta.full && s->meta.matrix==9 && transfer!=1,
                    "P010 requires unchanged limited BT.2020 NCL PQ/HLG and encodeOnly");
            if(copy){
                require(!copy(s->meta.luma,s->meta.pitch,slot.pixels,int(slot.pitch),width,height),
                        "P010 device copy failed");
            }else{
                check(cudaMemcpy2DAsync(slot.pixels,slot.pitch,s->meta.luma,s->meta.pitch,
                    size_t(width)*2,height+height/2,cudaMemcpyDeviceToDevice,0));
            }
        }else if(s->direct && transfer==16 && !s->cube && !s->meta.full &&
                 s->meta.matrix==9 && s->meta.bits==10){
            pack420<true><<<dim3((width+63)/64,(height+15)/16),dim3(32,8)>>>(
                0,slot.pixels,int(slot.pitch/2),width,height,transfer,s->meta,s->color,nullptr,0);
        }else pack420<false><<<dim3((width+31)/32,(height+31)/32),dim3(16,16)>>>(s->direct?0:s->shared.surface,slot.pixels,int(slot.pitch/2),width,height,transfer,s->meta,s->color,s->cube,s->edge);
        check(cudaGetLastError());
        // The next conversion uses the same stream, so texture reuse stays ordered.
        slot.deferred=background && defer;
        if(slot.deferred)check(cudaEventRecord(slot.packed,0));
        else check(cudaStreamSynchronize(0));
        if(!background){issue(slot);retrieve(slot);packet.swap(slot.bytes);return;}
        if(!pending.valid())pending=std::async(std::launch::async,[this]{worker();});
        std::lock_guard<std::mutex> guard(mutex);
        if(failure)std::rethrow_exception(failure);
        ++sent;ready.notify_all();
    }
    void issue(Slot& slot){
        auto& mapped=slot.mapped;
        auto stream=slot.stream;
        if(slot.deferred)check(cudaEventSynchronize(slot.packed));
        NV_ENC_MAP_INPUT_RESOURCE input{};input.version=NV_ENC_MAP_INPUT_RESOURCE_VER;input.registeredResource=slot.registered;
        ok(api.nvEncMapInputResource(session,&input),"Map NVENC input");mapped=input.mappedResource;
        NV_ENC_PIC_PARAMS pic{};pic.version=NV_ENC_PIC_PARAMS_VER;
        pic.pictureStruct=NV_ENC_PIC_STRUCT_FRAME;pic.inputBuffer=mapped;pic.outputBitstream=stream;
        pic.inputWidth=width;pic.inputHeight=height;pic.inputPitch=unsigned(slot.pitch);
        pic.inputTimeStamp=count;pic.frameIdx=unsigned(count);pic.bufferFmt=input.mappedBufferFmt;
        ok(api.nvEncEncodePicture(session,&pic),"Encode frame");
        count++;
    }
    void retrieve(Slot& slot){
        auto& mapped=slot.mapped;
        auto stream=slot.stream;
        NV_ENC_LOCK_BITSTREAM lock{};lock.version=NV_ENC_LOCK_BITSTREAM_VER;lock.outputBitstream=stream;
        ok(api.nvEncLockBitstream(session,&lock),"Wait for packet");
        auto data=(unsigned char*)lock.bitstreamBufferPtr;
        try{
            if(sink){
                DWORD written=0;
                require(WriteFile(sink,data,lock.bitstreamSizeInBytes,&written,nullptr) &&
                        written==lock.bitstreamSizeInBytes,"HEVC output write failed");
            }else slot.bytes.assign(data,data+lock.bitstreamSizeInBytes);
        }
        catch(...){api.nvEncUnlockBitstream(session,stream);throw;}
        ok(api.nvEncUnlockBitstream(session,stream),"Unlock packet");
        ok(api.nvEncUnmapInputResource(session,mapped),"Unmap input");mapped=nullptr;
    }
    void finish(){
        stop();if(failure)std::rethrow_exception(failure);
        if(finished)return;
        NV_ENC_PIC_PARAMS pic{};pic.version=NV_ENC_PIC_PARAMS_VER;pic.encodePicFlags=NV_ENC_PIC_FLAG_EOS;
        ok(api.nvEncEncodePicture(session,&pic),"Drain encoder");finished=true;
    }
};
}
API void* kiri_hevc_fast(Bridge* s,int num,int den,int qp,char* error){
    try{
        require(s && s->dx12,"Select DirectX 12 or encodeOnly");
        auto e=std::make_unique<Hevc>();e->init(s,num,den,qp,true);return e.release();
    }catch(const std::exception& e){snprintf(error,512,"%s",e.what());return nullptr;}
}
API void* kiri_hevc_open(Bridge* s,int num,int den,int qp,char* error){
    try{
        require(s && s->dx12,"Select DirectX 12 or encodeOnly");
        auto e=std::make_unique<Hevc>();e->init(s,num,den,qp);return e.release();
    }catch(const std::exception& e){snprintf(error,512,"%s",e.what());return nullptr;}
}
API int kiri_hevc_sink(Hevc* e,HANDLE output,char* error){
    try{
        require(!e->sink && !e->sent && !e->count && output && output!=INVALID_HANDLE_VALUE &&
                GetFileType(output)==FILE_TYPE_DISK,"Expected a new disk output");
        HANDLE duplicate=nullptr;
        require(DuplicateHandle(GetCurrentProcess(),output,GetCurrentProcess(),&duplicate,
                                0,FALSE,DUPLICATE_SAME_ACCESS),"Cannot duplicate HEVC output");
        e->sink=duplicate;
        return 0;
    }catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_ack(Hevc* e,char* error){
    try{require(e->sink,"No output configured");e->collect();return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_frame(Hevc* e,Bridge* s,const unsigned char** data,char* error){
    try{e->submit(s);*data=e->packet.data();return int(e->packet.size());}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_close(Hevc* e,char* error){
    std::unique_ptr<Hevc> owner(e);
    try{e->finish();return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_queue(Hevc* e,Bridge* s,char* error){
    try{e->submit(s,true);return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_collect(Hevc* e,const unsigned char** data,char* error){
    try{
        require(e->pending.valid(),"No queued frame");
        e->collect();*data=e->packet.data();return int(e->packet.size());
    }catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_buffers(Hevc* e,int n,char* error){
    try{e->configure(n);return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_defer(Hevc* e,Bridge* s,char* error){
    try{e->submit(s,true,true);return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
API int kiri_hevc_p010(Hevc* e,Bridge* s,Hevc::Copy420 copy,char* error){
    try{e->submit(s,true,true,true,copy);return 0;}
    catch(const std::exception& ex){snprintf(error,512,"%s",ex.what());return -1;}
}
