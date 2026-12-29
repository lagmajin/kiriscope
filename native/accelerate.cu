// Optional CUDA extension. All mutable state belongs to the calling session.
#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <climits>
#include <algorithm>
#include <cub/device/device_radix_sort.cuh>
#include <cstdint>
#include <new>
#ifdef _WIN32
#define KAPI extern "C" __declspec(dllexport)
#else
#define KAPI extern "C"
#endif
using Z=cufftDoubleComplex;
using Byte=unsigned char;
using U64=unsigned long long;
template<class T> struct Allocation{
    T* p=nullptr;
    size_t n=0;
    ~Allocation(){cudaFree(p);}
    void resize(size_t size){
        if(n>=size)return;
        T* next=nullptr;
        if(cudaMalloc(&next,size*sizeof(T)))throw 1;
        cudaFree(p);p=next;n=size;
    }
    void upload(const T* data,size_t size){
        resize(size);
        if(cudaMemcpy(p,data,sizeof(T)*size,cudaMemcpyHostToDevice))throw 2;
    }
    void read(T* data,size_t size){
        if(size>n || cudaMemcpy(data,p,sizeof(T)*size,cudaMemcpyDeviceToHost))throw 3;
    }
};
struct Point {
    double x,y,angle;
    int level,score;
    U64 bits[4];
};
static_assert(sizeof(Point)==64);
struct Session{
    cufftHandle single=0;
    int singleW=0,singleH=0;
    Allocation<cufftComplex> fp32;
    cufftHandle fft=0;
    int w=0,h=0;
    Allocation<Z> plane;
    Allocation<double> values;
    Allocation<Byte> original,scaled,scores,blurred;
    Allocation<unsigned> peaks,nearest,sorted,counts,pairs;
    Allocation<Byte> sortSpace;
    Allocation<Point> resident[2];
    int limits[2]={};
    bool paired=false;
    Allocation<Point> points,other;
    Allocation<int2> offsets;
    ~Session(){if(fft)cufftDestroy(fft);if(single)cufftDestroy(single);}
};
KAPI Session* kiri_accel_open(){return new(std::nothrow) Session;}
KAPI void kiri_accel_close(Session* s){delete s;}

__device__ int perm(int j,int n){return j%2?n-1-j/2:j/2;}
__device__ double scale(int k,int n){return sqrt((k?2.:1.)/n);}
__device__ Z rotateZ(Z v,double a){
    double c,s;sincos(a,&s,&c);
    return {v.x*c-v.y*s,v.x*s+v.y*c};
}
__global__ void prepareDct(Z* z,const double* v,int w,int h,int inverse){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    if(!inverse){z[perm(y,h)*w+perm(x,w)]={v[i],0};return;}
    double a=v[i],b=x?v[y*w+w-x]:0,c=y?v[(h-y)*w+x]:0,d=x&&y?v[(h-y)*w+w-x]:0;
    double f=1./(scale(x,w)*scale(y,h));
    z[i]=rotateZ({(a-d)*f,-(b+c)*f},1.5707963267948966*(double(x)/w+double(y)/h));
}
__global__ void finishDct(const Z* z,double* v,int w,int h,int inverse){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    if(inverse){v[i]=z[perm(y,h)*w+perm(x,w)].x/(w*h);return;}
    double a=1.5707963267948966*x/w,b=1.5707963267948966*y/h;
    v[i]=.5*scale(x,w)*scale(y,h)*(rotateZ(z[i],-a-b).x+
        rotateZ(z[y*w+(x?w-x:0)],a-b).x);
}
__global__ void normalize(Z* z,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){z[i].x/=n;z[i].y/=n;}
}
KAPI int kiri_transform(Session* s,void* data,int w,int h,int cosine,int inverse){
    if(!s||!data||w<1||h<1||int64_t(w)*h>(1<<26))return -1;
    try{
        int n=w*h,blocks=(n+255)/256;
        if(w!=s->w||h!=s->h){
            if(s->fft)cufftDestroy(s->fft);
            s->fft=0;s->w=s->h=0;
            if(cufftPlan2d(&s->fft,h,w,CUFFT_Z2Z))return -2;
            s->w=w;s->h=h;
        }
        if(cosine){
            s->plane.resize(n);
            s->values.upload((double*)data,n);
            prepareDct<<<blocks,256>>>(s->plane.p,s->values.p,w,h,inverse);
        }else s->plane.upload((Z*)data,n);
        if(cufftExecZ2Z(s->fft,s->plane.p,s->plane.p,inverse?CUFFT_INVERSE:CUFFT_FORWARD))return -3;
        if(cosine){
            finishDct<<<blocks,256>>>(s->plane.p,s->values.p,w,h,inverse);
            s->values.read((double*)data,n);
        }else{
            if(inverse)normalize<<<blocks,256>>>(s->plane.p,n);
            s->plane.read((Z*)data,n);
        }
        return int(cudaGetLastError());
    }catch(...){return -4;}
}

__global__ void resizeLevel(const Byte* src,int W,int H,int pitch,Byte* dst,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    double x=(i%w+.5)*W/w-.5,y=(i/w+.5)*H/h-.5;
    int a=int(x),b=int(y),c=min(W-1,a+1),d=min(H-1,b+1);
    x-=a;y-=b;
    dst[i]=Byte(.5+((1-y)*((1-x)*src[b*pitch+a]+x*src[b*pitch+c])+y*((1-x)*src[d*pitch+a]+x*src[d*pitch+c])));
}
__device__ unsigned runs(unsigned m){
    m|=m<<16;
    unsigned base=m;
    m&=m>>1;m&=m>>2;m&=m>>4;
    return m&(base>>8)&65535;
}
__global__ void corners(const Byte* src,Byte* scores,int w,int h,int pitch,int threshold){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    scores[i]=0;
    if(x<16||x>=w-16||y<16||y>=h-16)return;
    const int dx[16]={0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[16]={-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned bright=0,dark=0;
    int pos=y*pitch+x;
    int center=src[pos],delta[16];
    #pragma unroll
    for(int j=0;j<16;j++){
        int d=src[pos+dy[j]*pitch+dx[j]]-center;
        delta[j]=abs(d);
        bright|=unsigned(d>threshold)<<j;dark|=unsigned(d< -threshold)<<j;
    }
    int score=0;
    for(unsigned bits=runs(bright)|runs(dark);bits;bits&=bits-1){
        int start=__ffs(bits)-1,v=255;
        for(int j=0;j<9;j++)v=min(v,delta[(start+j)&15]);
        score=max(score,v);
    }
    scores[i]=score;
}
__global__ void suppress(const Byte* scores,int w,int n,unsigned* peaks){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    peaks[i]=0xffffffffu;
    if(!scores[i])return;
    int s=scores[i];
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        int j=i+y*w+x;
        if(scores[j]>s||(scores[j]==s && j<i))return;
    }
    peaks[i]=(unsigned(255-s)<<24)|unsigned(i);
}
__device__ int mirror(int i,int n){return i<0?-i:i>=n?2*n-2-i:i;}
__global__ void smoothOrb(const Byte* src,double* tmp,Byte* dst,int w,int h,int pitch,bool vertical){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    const double weights[]={0.21610594100794114,0.19071282356963737,0.131074878967366,0.07015932695902607};
    double sum=0;
    for(int j=-3;j<=3;j++)sum+=weights[abs(j)]*(vertical?tmp[mirror(y+j,h)*w+x]:src[y*pitch+mirror(x+j,w)]);
    if(vertical)dst[i]=Byte(sum+.5);else tmp[i]=sum;
}
__device__ int sampleOrb(const Byte* image,int i,int w,int2 q,double a,double b){
    return image[i+int(round(a*q.x-b*q.y))+w*int(round(b*q.x+a*q.y))];
}
__global__ void describeOrb(const Byte* src,const Byte* smooth,int w,int h,int W,int H,int pitch,int level,
                            const unsigned* peaks,const int2* pattern,Point* output,const unsigned* range){
    if(blockIdx.x>=range[1])return;
    output+=range[0];
    int lane=threadIdx.x;
    unsigned key=peaks[blockIdx.x];
    int i=key&0xffffff,mx=0,my=0;
    for(int p=lane;p<961;p+=32){
        int x=p%31-15,y=p/31-15;
        if(x*x+y*y<=225){int value=src[(i/w+y)*pitch+i%w+x];mx+=x*value;my+=y*value;}
    }
    for(int jump=16;jump;jump>>=1){
        mx+=__shfl_down_sync(~0u,mx,jump);
        my+=__shfl_down_sync(~0u,my,jump);
    }
    auto& p=output[blockIdx.x];
    double angle=0;
    if(!lane){
        angle=atan2(double(my),double(mx));
        p.angle=angle;p.score=255-(key>>24);p.level=level;
        p.x=(i%w+.5)*W/w-.5;p.y=(i/w+.5)*H/h-.5;
    }
    angle=__shfl_sync(~0u,angle,0);
    double a,b;sincos(angle,&b,&a);
    for(int j=0;j<8;j++){
        int t=2*(j*32+lane);
        unsigned bits=__ballot_sync(~0u,sampleOrb(smooth,i,w,pattern[t],a,b)<sampleOrb(smooth,i,w,pattern[t+1],a,b));
        if(!lane){
            if(j%2)p.bits[j/2]|=U64(bits)<<32;
            else p.bits[j/2]=bits;
        }
    }
}
// counts[0..1] contain the two final sizes, counts[2..3] describe this level.
__global__ void choose(const unsigned* keys,int n,unsigned* counts,int slot,int limit,double sum){
    int base=counts[slot],left=0,right=min(n,int(round((limit-base)/sum)));
    while(left<right){
        int mid=(left+right)/2;
        if(keys[mid]!=0xffffffffu)left=mid+1;else right=mid;
    }
    counts[2]=base;counts[3]=left;counts[slot]=base+left;
}

KAPI int kiri_orb_stage(Session* s,int slot,const Byte* data,int pitch,int W,int H,int limit,
                        int levels,int threshold,const int2* pattern,int device){
    if(!s||slot<0||slot>1||!data||!pattern||W<1||H<1||pitch<W||int64_t(W)*H>(1<<24)||
        limit<1||limit>65535||levels<1||levels>32||threshold<0||threshold>255)return -1;
    s->paired=false;s->limits[slot]=0;
    try{
        if(int64_t(pitch)*H>INT_MAX)return -8;
        if(!device){
            s->original.resize(W*H);
            if(cudaMemcpy2D(s->original.p,W,data,pitch,W,H,cudaMemcpyHostToDevice))return -2;
            data=s->original.p;pitch=W;
        }
        if(!s->offsets.p)s->offsets.upload(pattern,512);
        s->counts.resize(5);s->resident[slot].resize(limit);
        if(cudaMemset(s->counts.p+slot,0,sizeof(unsigned)))return -3;
        double factor=1;
        for(int level=0;level<levels;level++,factor*=1.2){
            int w=int(round(W/factor)),h=int(round(H/factor));
            if(w<33||h<33)break;
            int n=w*h,g=(n+255)/256;
            auto src=data;
            if(level){
                s->scaled.resize(n);
                resizeLevel<<<g,256>>>(src,W,H,pitch,s->scaled.p,w,h);
                src=s->scaled.p;
            }
            s->scores.resize(n);s->peaks.resize(n);s->sorted.resize(n);
            corners<<<g,256>>>(src,s->scores.p,w,h,level?w:pitch,threshold);
            suppress<<<g,256>>>(s->scores.p,w,n,s->peaks.p);
            size_t bytes=0;
            if(cub::DeviceRadixSort::SortKeys(nullptr,bytes,s->peaks.p,s->sorted.p,n))return -4;
            s->sortSpace.resize(bytes);
            if(cub::DeviceRadixSort::SortKeys(s->sortSpace.p,bytes,s->peaks.p,s->sorted.p,n))return -5;
            double sum=1,weight=1;
            for(int j=level+1;j<levels;j++){weight/=1.5;sum+=weight;}
            choose<<<1,1>>>(s->sorted.p,n,s->counts.p,slot,limit,sum);
            s->values.resize(n);s->blurred.resize(n);
            for(int j=0;j<2;j++)smoothOrb<<<g,256>>>(src,s->values.p,s->blurred.p,w,h,level?w:pitch,j);
            describeOrb<<<limit,32>>>(src,s->blurred.p,w,h,W,H,level?w:pitch,level,s->sorted.p,s->offsets.p,
                                        s->resident[slot].p,s->counts.p+2);
        }
        if(cudaGetLastError() || (device && cudaStreamSynchronize(0)))return -6;
        s->limits[slot]=limit;
        return 0;
    }catch(...){return -7;}
}
KAPI int kiri_orb_points(Session* s,int slot,Point* out,int limit){
    if(!s||slot<0||slot>1||!out||!s->limits[slot]||limit<s->limits[slot])return -1;
    unsigned n=0;
    if(cudaMemcpy(&n,s->counts.p+slot,4,cudaMemcpyDeviceToHost))return -2;
    try{if(n)s->resident[slot].read(out,n);return int(n);}catch(...){return -3;}
}
KAPI int kiri_orb(Session* s,const Byte* data,int W,int H,Point* out,int limit,int levels,int threshold,const int2* pattern){
    int err=kiri_orb_stage(s,0,data,W,W,H,limit,levels,threshold,pattern,0);
    return err?err:kiri_orb_points(s,0,out,limit);
}

__global__ void nearest(const Point* a,const Point* b,int m,unsigned* result,const unsigned* counts=nullptr,int slot=0){
    int i=blockIdx.x;
    if(counts){if(i>=counts[slot])return;m=counts[1-slot];}
    unsigned best=~0u;
    for(int j=threadIdx.x;j<m;j+=32){
        int d=0;
        #pragma unroll
        for(int k=0;k<4;k++)d+=__popcll(a[i].bits[k]^b[j].bits[k]);
        best=min(best,(unsigned(d)<<16)|unsigned(j));
    }
    for(int jump=16;jump;jump>>=1)best=min(best,__shfl_down_sync(~0u,best,jump));
    if(!threadIdx.x)result[i]=best;
}
KAPI int kiri_nearest(Session* s,const Point* a,int n,const Point* b,int m,unsigned* result){
    if(!s||!a||!b||!result||n<1||m<1||n>65535||m>65535)return -1;
    try{
        s->points.upload(a,n);s->other.upload(b,m);s->nearest.resize(n+m);
        nearest<<<n,32>>>(s->points.p,s->other.p,m,s->nearest.p);
        nearest<<<m,32>>>(s->other.p,s->points.p,n,s->nearest.p+n);
        s->nearest.read(result,n+m);
        return int(cudaGetLastError());
    }catch(...){return -2;}
}

// Only the compact accepted list is copied to the host. Preserve query order.
__global__ void compactPairs(unsigned* counts,const unsigned* ab,const unsigned* ba,
                             unsigned* pairs,int maxDistance){
    __shared__ unsigned base;
    if(threadIdx.x==0)base=0;
    __syncthreads();
    for(int i=0;i<counts[0];i+=32){
        unsigned j=i+threadIdx.x,v=j<counts[0]?ab[j]:~0u;
        unsigned k=v&65535u;
        bool ok=(v>>16)<=maxDistance && k<counts[1] && (ba[k]&65535u)==j;
        unsigned mask=__ballot_sync(~0u,ok);
        if(ok){
            int offset=base+__popc(mask&((1u<<threadIdx.x)-1));
            pairs[2*offset]=j;pairs[2*offset+1]=v;
        }
        __syncwarp();
        if(!threadIdx.x)base+=__popc(mask);
        __syncwarp();
    }
    if(!threadIdx.x)counts[4]=base;
}
KAPI int kiri_orb_pair(Session* s,int maxDistance){
    if(!s||!s->limits[0]||!s->limits[1]||maxDistance<0||maxDistance>256)return -1;
    s->paired=false;
    try{
        int n=s->limits[0],m=s->limits[1];
        s->nearest.resize(n+m);s->pairs.resize(2*n);
        for(int i=0;i<2;i++)nearest<<<s->limits[i],32>>>(s->resident[i].p,s->resident[1-i].p,
            0,s->nearest.p+i*n,s->counts.p,i);
        compactPairs<<<1,32>>>(s->counts.p,s->nearest.p,s->nearest.p+n,s->pairs.p,maxDistance);
        if(cudaGetLastError())return -2;
        s->paired=true;return 0;
    }catch(...){return -3;}
}
KAPI int kiri_orb_results(Session* s,unsigned* pairs,int limit){
    if(!s||!s->paired||!pairs||limit<s->limits[0])return -1;
    unsigned n=0;
    if(cudaMemcpy(&n,s->counts.p+4,4,cudaMemcpyDeviceToHost))return -2;
    try{if(n)s->pairs.read(pairs,2*n);return int(n);}catch(...){return -3;}
}

__global__ void normalize32(cufftComplex* z,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){z[i].x/=n;z[i].y/=n;}
}
KAPI int kiri_spectrum(Session* s,cufftComplex* data,int w,int h,int op){
    if(!s||op<0||op>3||((op==0||op==3)&&!data)||w<1||h<1||int64_t(w)*h>(1<<26))return -1;
    try{
        if(op && (!s->fp32.p||w!=s->singleW||h!=s->singleH))return -1;
        if(w!=s->singleW||h!=s->singleH){
            if(s->single)cufftDestroy(s->single);
            s->single=0;s->singleW=s->singleH=0;
            if(cufftPlan2d(&s->single,h,w,CUFFT_C2C))return -2;
            s->singleW=w;s->singleH=h;
        }
        int n=w*h;
        if(!op){s->fp32.upload(data,n);return 0;}
        if(op==3){s->fp32.read(data,n);return 0;}
        bool inverse=op==2;
        if(cufftExecC2C(s->single,s->fp32.p,s->fp32.p,inverse?CUFFT_INVERSE:CUFFT_FORWARD))return -3;
        if(inverse)normalize32<<<(n+255)/256,256>>>(s->fp32.p,n);
        if(cudaStreamSynchronize(0)!=cudaSuccess)return -5;
        return int(cudaGetLastError());
    }catch(...){return -4;}
}

KAPI int kiri_fft32(Session* s,cufftComplex* data,int w,int h,int inverse){
    int status=kiri_spectrum(s,data,w,h,0);
    if(!status)status=kiri_spectrum(s,nullptr,w,h,inverse?2:1);
    return status?status:kiri_spectrum(s,data,w,h,3);
}

__global__ void frequencyGain(cufftComplex* z,int w,int h,float scale,int high,float lower=0){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    float u=float(min(x,w-x))/w,v=float(min(y,h-y))/h;
    float g=expf(-(u*u+v*v)*scale);
    if(high==3)g*=1-expf(-(u*u+v*v)*lower);
    else if(high==2)g=2-g;
    else if(high)g=1-g;
    z[i].x*=g;z[i].y*=g;
}
KAPI int kiri_band(Session* s,float lower,float upper){
    if(!s||!s->fp32.p||!(lower>upper && upper>0))return -1;
    frequencyGain<<<(s->singleW*s->singleH+255)/256,256>>>(s->fp32.p,s->singleW,s->singleH,upper,3,lower);
    return int(cudaStreamSynchronize(0));
}
KAPI int kiri_frequency(Session* s,float scale,int high){
    if(!s||!s->fp32.p||!(scale>0))return -1;
    frequencyGain<<<(s->singleW*s->singleH+255)/256,256>>>(s->fp32.p,s->singleW,s->singleH,scale,high);
    return int(cudaStreamSynchronize(0));
}

__global__ void seedFlow(const Point* p,float2* xy,unsigned n){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)xy[i]=make_float2(float(p[i].x),float(p[i].y));
}
// Called immediately after host-backed slot 0, on the same CUDA device.
KAPI int kiri_seed_flow(Session* s,unsigned* dst,unsigned n,int bytes){
    if(!s||!s->limits[0]||!s->original.p)return -1;
    if(!dst){
        unsigned count=0;
        if(cudaMemcpy(&count,s->counts.p,4,cudaMemcpyDeviceToHost))return -2;
        return count<=s->limits[0]?int(count):-3;
    }
    if(!n||n>s->limits[0]||bytes<=0)return -4;
    seedFlow<<<(n+255)/256,256>>>(s->resident[0].p,reinterpret_cast<float2*>(dst+20),n);
    if(cudaGetLastError()||cudaMemcpy(dst+20+2*n,s->original.p,bytes,cudaMemcpyDeviceToDevice))return -5;
    return int(cudaStreamSynchronize(0));
}
#include "de00.cuh"
