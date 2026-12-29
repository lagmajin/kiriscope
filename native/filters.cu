// Optional CUDA backend for interleaved 8-bit filters. One handle per stream.
#include <cuda_runtime.h>
#include <new>
#include <cmath>
#include <cstdint>
using Byte=unsigned char;
struct Buffers {
    Byte *src=nullptr,*dst=nullptr;
    double *coeff=nullptr;
    size_t input=0,output=0,count=0;
    ~Buffers(){cudaFree(src);cudaFree(dst);cudaFree(coeff);}
};
template<class T> bool reserve(T*& ptr,size_t& capacity,size_t need){
    if(need<=capacity)return true;
    T* p=nullptr;
    if(cudaMalloc(&p,need*sizeof(T))!=cudaSuccess)return false;
    cudaFree(ptr);ptr=p;capacity=need;
    return true;
}
__device__ int reflect(int x,int n){
    if(n==1)return 0;
    x=abs(x)%(2*n-2);
    return min(x,2*n-2-x);
}
__global__ void filter(const Byte* src,Byte* dst,int w,int h,int c,int W,int H,
                       int op,int r,const double* coeff,int kw,int kh){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=W*H*c)return;
    int k=i%c,x=i/c%W,y=i/c/W;
    double v=0;
    if(op==0){
        double u=fmax(0.,(x+.5)*w/W-.5),t=fmax(0.,(y+.5)*h/H-.5);
        int a=int(u),b=int(t),d=min(a+1,w-1),e=min(b+1,h-1);
        u-=a;t-=b;
        v=(1-t)*((1-u)*src[(b*w+a)*c+k]+u*src[(b*w+d)*c+k])
               +t*((1-u)*src[(e*w+a)*c+k]+u*src[(e*w+d)*c+k]);
    }else if(op==1){
        for(int j=0;j<kh;++j)for(int l=0;l<kw;++l){
            int X=reflect(x+l-kw/2,w),Y=reflect(y+j-kh/2,h);
            v+=coeff[j*kw+l]*src[(Y*w+X)*c+k];
        }
    }else if(op==5){
        v=src[i]>r?255:0;
    }else{
        int sum=op==3?255:0;
        for(int j=-r;j<=r;++j)for(int l=-r;l<=r;++l){
            int X=min(w-1,max(0,x+l)),Y=min(h-1,max(0,y+j));
            int p=src[(Y*w+X)*c+k];
            sum=op==2?max(sum,p):op==3?min(sum,p):sum+p;
        }
        v=op==4?double(sum)/((2*r+1)*(2*r+1)):sum;
    }
    dst[i]=Byte(fmin(255.,fmax(0.,v+.5)));
}
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
API void kiri_filters_close(Buffers* b){delete b;}
API int kiri_filters_run(Buffers** handle,const Byte* src,Byte* dst,int w,int h,int c,
                         int W,int H,int op,int r,const double* kernel,int kw,int kh){
    if(!handle||!src||!dst||w<=0||h<=0||W<=0||H<=0||c<1||c>4||
       int64_t(w)*h>(1<<26)||int64_t(W)*H>(1<<26)||op<0||op>5||
       (op!=0&&(w!=W||h!=H))||r<0||r>255||
       (op==1&&(!kernel||kw<=0||kh<=0||kw>63||kh>63)))return 1;
    if(!*handle)*handle=new(std::nothrow) Buffers;
    if(!*handle)return 2;
    auto& b=**handle;
    int n=w*h*c,m=W*H*c;
    if(!reserve(b.src,b.input,n)||!reserve(b.dst,b.output,m))return 3;
    if(cudaMemcpy(b.src,src,n,cudaMemcpyHostToDevice))return 4;
    if(op==1 && (!reserve(b.coeff,b.count,kw*kh)||
        cudaMemcpy(b.coeff,kernel,kw*kh*sizeof(double),cudaMemcpyHostToDevice)))return 5;
    filter<<<(m+255)/256,256>>>(b.src,b.dst,w,h,c,W,H,op,r,b.coeff,kw,kh);
    if(cudaGetLastError())return 6;
    return int(cudaMemcpy(dst,b.dst,m,cudaMemcpyDeviceToHost));
}
