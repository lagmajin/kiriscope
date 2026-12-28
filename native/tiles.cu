#include <cuda_runtime.h>
#include <climits>

// Layout [batch, outer, length, inner]. Tile-major order matches torch.cat.
__global__ void remap(const float* src,float* dst,int total,int planes,int length,
                      int inner,int tiles,int halo,bool join){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    int width=length/tiles,span=width+2*halo;
    int row=i/inner, col=i%inner;
    if(join){
        int pos=row%length,part=pos/width;
        int k=((part*planes+row/length)*span+pos%width+halo)*inner+col;
        dst[i]=src[k];
    }else{
        int plane=row/span;
        int pos=plane/planes*width+row%span-halo;
        dst[i]=(pos<0||pos>=length)?0.f:src[((plane%planes)*length+pos)*inner+col];
    }
}
extern "C" __declspec(dllexport) int kiriTiles(const float* src,float* dst,int planes,
        int length,int inner,int tiles,int halo,int join,cudaStream_t stream){
    if(!src||!dst||src==dst||planes<=0||length<=0||inner<=0||tiles<=0||
       length%tiles||halo<0||halo>(INT_MAX-length)/2/tiles)return 1;
    int extent=length+2*tiles*halo;
    if(planes>INT_MAX/extent/inner)return 1;
    int total=planes*(join?length:extent)*inner;
    remap<<<(total-1)/256+1,256,0,stream>>>(src,dst,total,planes,length,inner,tiles,halo,join);
    return int(cudaGetLastError());
}

// Assign each block a contiguous tile-plane. Clamp just the external halo.
template<class T> __global__ void tilePlane(const T* src,T* dst,int planes,
        int width,int tiles,int halo,bool join){
    int plane=blockIdx.x%planes,part=blockIdx.x/planes;
    int span=width+2*halo,base=plane*tiles*width+part*width;
    int tile=blockIdx.x*span;
    if(join){
        for(int i=threadIdx.x;i<width;i+=blockDim.x)
            dst[base+i]=src[tile+halo+i];
    }else{
        for(int i=threadIdx.x;i<span;i+=blockDim.x){
            int pos=part*width+i-halo;
            dst[tile+i]=(pos<0||pos>=tiles*width)?T{}:src[(base-halo)+i];
        }
    }
}
extern "C" __declspec(dllexport) int kiriTilePlanes(const float* src,float* dst,int planes,
        int length,int inner,int tiles,int halo,int join,cudaStream_t stream){
    if(!src||!dst||src==dst||planes<=0||length<=0||inner<=0||tiles<=0||
       length%tiles||halo<0||halo>(INT_MAX-length)/2/tiles)return 1;
    int extent=length+2*tiles*halo;
    if(planes>INT_MAX/extent/inner)return 1;
    int width=length/tiles*inner,pad=halo*inner;
    if(!((width|pad)&3)&&!((reinterpret_cast<size_t>(src)|reinterpret_cast<size_t>(dst))&15))
        tilePlane<<<planes*tiles,128,0,stream>>>((const float4*)src,(float4*)dst,planes,width/4,tiles,pad/4,join);
    else tilePlane<<<planes*tiles,(width<=64?64:128),0,stream>>>(src,dst,planes,width,tiles,pad,join);
    return int(cudaGetLastError());
}
