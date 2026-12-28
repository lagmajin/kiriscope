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
