// Optional Windows ICM / OpenColorIO plug-in. Input and output are packed RGB.
#define NOMINMAX
#include <windows.h>
#include <icm.h>
#include <OpenColorIO/OpenColorIO.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <cstdio>
namespace OCIO=OCIO_NAMESPACE;
#define EXPORT extern "C" __declspec(dllexport)
namespace {
struct Profile {
    HPROFILE handle;
    explicit Profile(const wchar_t* path){
        PROFILE p{PROFILE_FILENAME,const_cast<wchar_t*>(path),DWORD((wcslen(path)+1)*sizeof(wchar_t))};
        handle=OpenColorProfileW(&p,PROFILE_READ,FILE_SHARE_READ,OPEN_EXISTING);
        if(!handle)throw std::runtime_error("Cannot open ICC profile");
        PROFILEHEADER header{};
        if(!GetColorProfileHeader(handle,&header)||header.phDataColorSpace!=SPACE_RGB){
            CloseColorProfile(handle);throw std::runtime_error("Expected an RGB profile");
        }
    }
    ~Profile(){CloseColorProfile(handle);}
};
struct Transform {HTRANSFORM h;~Transform(){if(h)DeleteColorTransform(h);}};
WORD code(float x){return WORD(std::round(std::clamp(x,0.f,1.f)*65535));}
}
EXPORT int kiri_icc(const wchar_t* a,const wchar_t* b,DWORD intent,float* data,int n,char* error){
    try{
        Profile src(a),dst(b);
        if(wcscmp(a,b)==0)return 0; // identity, no transfer-curve round trip
        HPROFILE profiles[]={src.handle,dst.handle};
        Transform t{CreateMultiProfileTransform(profiles,2,&intent,1,BEST_MODE,0)};
        if(!t.h)throw std::runtime_error("Cannot construct ICC transform");
        std::vector<COLOR> input(n),output(n);
        for(int i=0;i<n;i++)input[i].rgb={code(data[3*i]),code(data[3*i+1]),code(data[3*i+2])};
        if(!TranslateColors(t.h,input.data(),n,COLOR_RGB,output.data(),COLOR_RGB))
            throw std::runtime_error("ICC transformation failed");
        for(int i=0;i<n;i++){
            auto v=output[i].rgb;
            data[i*3]=v.red/65535.f;data[i*3+1]=v.green/65535.f;data[i*3+2]=v.blue/65535.f;
        }
        return 0;
    }catch(const std::exception& e){snprintf(error,512,"%s",e.what());return -1;}
}
EXPORT int kiri_ocio(const char* config,const char* src,const char* dst,float* data,int n,char* error){
    try{
        auto cfg=OCIO::Config::CreateFromFile(config);
        auto proc=cfg->getProcessor(src,dst)->getDefaultCPUProcessor();
        OCIO::PackedImageDesc image(data,n,1,3);
        proc->apply(image);
        return 0;
    }catch(const std::exception& e){snprintf(error,512,"%s",e.what());return -1;}
}
