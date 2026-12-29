// Optional CUDA extension. All mutable state belongs to the calling session.
#include <cuda_runtime.h>
#include <cufft.h>
#include <cmath>
#include <algorithm>
#include <vector>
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
    cufftHandle fft=0;
    int w=0,h=0;
    Allocation<Z> plane;
    Allocation<double> values;
    Allocation<Byte> original,scaled,scores,blurred;
    Allocation<unsigned> peaks,nearest;
    Allocation<Point> points,other;
    Allocation<int2> offsets;
    ~Session(){if(fft)cufftDestroy(fft);}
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

__global__ void resizeLevel(const Byte* src,int W,int H,Byte* dst,int w,int h){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    double x=(i%w+.5)*W/w-.5,y=(i/w+.5)*H/h-.5;
    int a=int(x),b=int(y),c=min(W-1,a+1),d=min(H-1,b+1);
    x-=a;y-=b;
    dst[i]=Byte(.5+((1-y)*((1-x)*src[b*W+a]+x*src[b*W+c])+y*((1-x)*src[d*W+a]+x*src[d*W+c])));
}
__device__ unsigned runs(unsigned m){
    m|=m<<16;
    unsigned base=m;
    m&=m>>1;m&=m>>2;m&=m>>4;
    return m&(base>>8)&65535;
}
__global__ void corners(const Byte* src,Byte* scores,int w,int h,int threshold){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    scores[i]=0;
    if(x<16||x>=w-16||y<16||y>=h-16)return;
    const int dx[16]={0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    const int dy[16]={-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3};
    unsigned bright=0,dark=0;
    int center=src[i],delta[16];
    #pragma unroll
    for(int j=0;j<16;j++){
        int d=src[i+dy[j]*w+dx[j]]-center;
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
    if(i>=n||!scores[i])return;
    int s=scores[i];
    for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++){
        int j=i+y*w+x;
        if(scores[j]>s||(scores[j]==s && j<i))return;
    }
    peaks[1+atomicAdd(peaks,1u)]=(unsigned(255-s)<<24)|unsigned(i);
}
__device__ int mirror(int i,int n){return i<0?-i:i>=n?2*n-2-i:i;}
__global__ void smoothOrb(const Byte* src,double* tmp,Byte* dst,int w,int h,bool vertical){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=w*h)return;
    int x=i%w,y=i/w;
    const double weights[]={0.21610594100794114,0.19071282356963737,0.131074878967366,0.07015932695902607};
    double sum=0;
    for(int j=-3;j<=3;j++)sum+=weights[abs(j)]*(vertical?tmp[mirror(y+j,h)*w+x]:src[y*w+mirror(x+j,w)]);
    if(vertical)dst[i]=Byte(sum+.5);else tmp[i]=sum;
}
__device__ int sampleOrb(const Byte* image,int i,int w,int2 q,double a,double b){
    return image[i+int(round(a*q.x-b*q.y))+w*int(round(b*q.x+a*q.y))];
}
__global__ void describeOrb(const Byte* src,const Byte* smooth,int w,int h,int W,int H,int level,
                            const unsigned* peaks,const int2* pattern,Point* output){
    int lane=threadIdx.x;
    unsigned key=peaks[blockIdx.x];
    int i=key&0xffffff,mx=0,my=0;
    for(int p=lane;p<961;p+=32){
        int x=p%31-15,y=p/31-15;
        if(x*x+y*y<=225){int value=src[i+y*w+x];mx+=x*value;my+=y*value;}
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
KAPI int kiri_orb(Session* s,const Byte* data,int W,int H,Point* out,int limit,int levels,int threshold,const int2* pattern){
    if(!s||!data||!out||!pattern||W<1||H<1||int64_t(W)*H>(1<<24)||limit<1||limit>65535||
       levels<1||levels>32||threshold<0||threshold>255)return -1;
    try{
        s->original.upload(data,W*H);
        s->offsets.upload(pattern,512);
        s->points.resize(limit);
        int count=0;
        double factor=1;
        for(int level=0;level<levels && count<limit;level++,factor*=1.2){
            int w=int(round(W/factor)),h=int(round(H/factor));
            if(w<33||h<33)break;
            int n=w*h,g=(n+255)/256;
            auto src=s->original.p;
            if(level){
                s->scaled.resize(n);
                resizeLevel<<<g,256>>>(src,W,H,s->scaled.p,w,h);
                src=s->scaled.p;
            }
            s->scores.resize(n);s->peaks.resize(n+1);
            corners<<<g,256>>>(src,s->scores.p,w,h,threshold);
            if(cudaMemset(s->peaks.p,0,sizeof(unsigned)))return -2;
            suppress<<<g,256>>>(s->scores.p,w,n,s->peaks.p);
            unsigned total=0;
            s->peaks.read(&total,1);
            if(!total)continue;
            // Sort only compacted candidates on the host, preserving CPU tie order.
            std::vector<unsigned> keys(total+1);
            s->peaks.read(keys.data(),keys.size());
            double sum=1,weight=1;
            for(int j=level+1;j<levels;j++){weight/=1.5;sum+=weight;}
            int take=std::min(int(total),int(round((limit-count)/sum)));
            if(!take)continue;
            std::partial_sort(keys.begin()+1,keys.begin()+1+take,keys.end());
            s->peaks.upload(keys.data()+1,take);
            s->values.resize(n);s->blurred.resize(n);
            for(int j=0;j<2;j++)smoothOrb<<<g,256>>>(src,s->values.p,s->blurred.p,w,h,j);
            describeOrb<<<take,32>>>(src,s->blurred.p,w,h,W,H,level,s->peaks.p,s->offsets.p,s->points.p+count);
            count+=take;
        }
        if(count)s->points.read(out,count);
        return cudaGetLastError()?-3:count;
    }catch(...){return -4;}
}

__global__ void nearest(const Point* a,const Point* b,int m,unsigned* result){
    int i=blockIdx.x;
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
