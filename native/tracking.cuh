#include <algorithm>
// Optional synchronous tracking ABI. Its presence is checked separately from v2.
namespace tracking {
struct Point { double x, y; };
struct State { Point p, v; double a, b, c; };
struct Job {
  int op, n, w, h, radius, extra;
  double threshold, margin;
  const unsigned char *a, *b;
  const Point *points, *centers;
  double *out;
  Buffer *scratch;
  size_t capacity;
  char error[512];
};
static_assert(sizeof(State)==56 && offsetof(Job,error)==96);

__global__ void kalman(State *states, const Point *z, int n) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  State s = states[i];
  s.p.x += s.v.x;
  s.p.y += s.v.y;
  s.a += 2*s.b + s.c + 0.25;
  s.b += s.c + 0.5;
  s.c += 1;
  if (z && isfinite(z[i].x) && isfinite(z[i].y)) {
    double k = s.a/(s.a+1), l = s.b/(s.a+1);
    s.v.x += l*(z[i].x-s.p.x);
    s.v.y += l*(z[i].y-s.p.y);
    s.p.x += k*(z[i].x-s.p.x);
    s.p.y += k*(z[i].y-s.p.y);
    s.c -= l*s.b;
    s.a = k;
    s.b = l;
  }
  states[i] = s;
}

// Borrow one graph-pool slot for the duration of this synchronous call.
struct Arena {
  unsigned char *base;
  size_t remaining;
  cudaStream_t stream;
};
struct Workspace {
  cudaStream_t stream;
  void *ptr;
  Workspace(Arena& arena, size_t bytes) : stream(arena.stream), ptr(arena.base) {
    bytes=(bytes+15)&~size_t(15);
    if (bytes>arena.remaining) throw std::runtime_error("Insufficient scratch space");
    arena.base+=bytes;
    arena.remaining-=bytes;
  }
  void copy(const void *src, size_t bytes) {
    check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, stream));
  }
};
using Pixel = unsigned char;
struct Peak { double value; int index; };
__device__ Peak reducePeak(Peak p, Peak *shared) {
  int k = threadIdx.x;
  shared[k] = p;
  __syncthreads();
  for (int n=128; n; n/=2) {
    if (k<n) {
      Peak q = shared[k+n];
      if (q.value > p.value || (q.value==p.value && q.index<p.index)) p=q;
      shared[k]=p;
    }
    __syncthreads();
  }
  Peak winner = shared[0];
  __syncthreads();
  return winner;
}

// One thread per possible displacement. Keep score maps on device.
__global__ void correlate(const Pixel *a,const Pixel *b,int w,int h,
                          const Point *p,const Point *q,int n,int radius,int half,
                          double *scores) {
  int side = 2*radius+1, area = side*side;
  int k = blockIdx.x*blockDim.x+threadIdx.x;
  if (k>=n*area) return;
  int i=k/area, ax=int(round(p[i].x)), ay=int(round(p[i].y));
  int bx=int(round(q[i].x))+k%side-radius, by=int(round(q[i].y))+k%area/side-radius;
  scores[k]=-2;
  if (min(min(ax,bx),min(ay,by))<half || max(ax,bx)>=w-half || max(ay,by)>=h-half) return;
  int s=0,t=0,ss=0,tt=0,st=0;
  for (int y=-half; y<=half; ++y) for (int x=-half; x<=half; ++x) {
    int u=a[(ay+y)*w+ax+x], v=b[(by+y)*w+bx+x];
    s+=u; t+=v; ss+=u*u; tt+=v*v; st+=u*v;
  }
  double count=(2*half+1)*(2*half+1);
  double va=ss-double(s)*s/count, vb=tt-double(t)*t/count;
  if (va>=16*count && vb>0)
    scores[k]=fmin(1.,fmax(-1.,(st-double(s)*t/count)/sqrt(va*vb)));
}

__global__ void selectPeaks(const double *scores,const Point *centers,int radius,
                            int half,double threshold,double margin,double *out) {
  __shared__ Peak shared[256];
  int i=blockIdx.x, side=2*radius+1, area=side*side;
  scores+=i*area;
  Peak local{-2,0};
  for (int j=threadIdx.x;j<area;j+=256)
    if (scores[j]>local.value) local={scores[j],j};
  Peak best=reducePeak(local,shared);
  local={-2,0};
  for (int j=threadIdx.x;j<area;j+=256) {
    if (abs(j%side-best.index%side)<=half/2 && abs(j/side-best.index/side)<=half/2) continue;
    if (scores[j]>local.value) local={scores[j],j};
  }
  Peak runner=reducePeak(local,shared);
  if (threadIdx.x) return;
  out+=5*i;
  out[0]=best.value<-1 ? 0 : round(centers[i].x)+best.index%side-radius;
  out[1]=best.value<-1 ? 0 : round(centers[i].y)+best.index/side-radius;
  out[2]=best.value<-1 ? NAN : best.value;
  out[3]=runner.value<-1 ? NAN : runner.value;
  out[4]=best.value>=threshold && (runner.value<-1 || best.value-runner.value>=margin);
}

struct Levels {
  Pixel *data[16];
  int w[16], h[16], last;
};
__constant__ double taps[4]={0.3990502796524549,0.2420362293761143,
                             0.05400558262241449,0.004433048175243746};
__global__ void down(Pixel *a,Pixel *b,int w,int h) {
  int i=blockIdx.x*blockDim.x+threadIdx.x, cols=(w+1)/2;
  if (i>=cols*((h+1)/2)) return;
  int x=2*(i%cols), y=2*(i/cols);
  double sum=0;
  for (int j=-3;j<=3;++j) {
    int row=min(h-1,max(0,y+j))*w;
    for (int k=-3;k<=3;++k)
      sum+=a[row+min(w-1,max(0,x+k))]*taps[abs(k)]*taps[abs(j)];
  }
  b[i]=Pixel(round(sum));
}
Levels pyramid(Workspace& mem,const Pixel *host,int w,int h,int radius,int levels) {
  mem.copy(host,size_t(w)*h);
  Levels f{};
  f.data[0]=static_cast<Pixel*>(mem.ptr);
  f.w[0]=w; f.h[0]=h;
  for (int l=1;l<=levels;++l) {
    int cols=(w+1)/2, rows=(h+1)/2;
    if (std::min(cols,rows)<2*radius+4) break;
    f.data[l]=f.data[l-1]+w*h;
    f.w[l]=cols; f.h[l]=rows; f.last=l;
    down<<<(cols*rows+255)/256,256,0,mem.stream>>>(f.data[l-1],f.data[l],w,h);
    check(cudaGetLastError());
    w=cols; h=rows;
  }
  return f;
}
__device__ double sampleAt(const Pixel *img,int w,double x,double y) {
  int u=int(x),v=int(y);
  img+=v*w+u;
  double a=x-u,b=y-v;
  return (1-b)*((1-a)*img[0]+a*img[1])+b*((1-a)*img[w]+a*img[w+1]);
}
__device__ double sumWarp(double x) {
  for (int k=16;k;k/=2) x+=__shfl_xor_sync(0xffffffff,x,k);
  return x;
}
__device__ bool inside(Point p,int w,int h,int r) {
  return p.x>=r+1 && p.y>=r+1 && p.x<w-2-r && p.y<h-2-r;
}
// One warp owns one point. A 15x15 patch needs at most eight samples per lane.
__device__ bool follow(const Levels& a,const Levels& b,Point start,int r,Point& result) {
  Point delta{};
  int side=2*r+1, count=side*side, lane=threadIdx.x%32;
  for (int l=a.last;l>=0;--l) {
    int w=a.w[l],h=a.h[l];
    Point p{start.x/(1<<l),start.y/(1<<l)};
    delta.x*=2; delta.y*=2;
    if (!inside(p,w,h,r)) { if (!l) return false; continue; }
    double gx[8],gy[8],ref[8],xx=0,xy=0,yy=0;
    #pragma unroll
    for (int k=0;k<8;++k) {
      int i=lane+32*k;
      if (i>=count) break;
      double x=p.x+i%side-r, y=p.y+i/side-r;
      auto img=a.data[l];
      gx[k]=(sampleAt(img,w,x+1,y)-sampleAt(img,w,x-1,y))*.5;
      gy[k]=(sampleAt(img,w,x,y+1)-sampleAt(img,w,x,y-1))*.5;
      ref[k]=sampleAt(img,w,x,y);
      xx+=gx[k]*gx[k]; xy+=gx[k]*gy[k]; yy+=gy[k]*gy[k];
    }
    xx=sumWarp(xx); xy=sumWarp(xy); yy=sumWarp(yy);
    double det=xx*yy-xy*xy;
    if (det<=(xx+yy)*count) { if (!l) return false; continue; }
    Point q{p.x+delta.x,p.y+delta.y};
    bool done=false;
    for (int iter=0;iter<30 && inside(q,w,h,r);++iter) {
      double bx=0,by=0;
      #pragma unroll
      for (int k=0;k<8;++k) {
        int i=lane+32*k;
        if (i>=count) break;
        double diff=ref[k]-sampleAt(b.data[l],w,q.x+i%side-r,q.y+i/side-r);
        bx+=diff*gx[k]; by+=diff*gy[k];
      }
      bx=sumWarp(bx); by=sumWarp(by);
      double dx=(yy*bx-xy*by)/det,dy=(xx*by-xy*bx)/det;
      q.x+=dx; q.y+=dy;
      if (dx*dx+dy*dy<=.0001) { done=inside(q,w,h,r); break; }
    }
    if (done) delta={q.x-p.x,q.y-p.y};
    else if (!l) return false;
  }
  result={start.x+delta.x,start.y+delta.y};
  return true;
}
__global__ void flow(Levels a,Levels b,const Point *p,int n,int r,double tol,double *out) {
  int i=(blockIdx.x*blockDim.x+threadIdx.x)/32;
  if (i>=n) return;
  Point q{},back{};
  double err=NAN;
  if (follow(a,b,p[i],r,q) && follow(b,a,q,r,back))
    err=hypot(back.x-p[i].x,back.y-p[i].y);
  if (threadIdx.x%32) return;
  bool ok=err<=tol;
  out+=5*i;
  out[0]=ok?q.x:p[i].x; out[1]=ok?q.y:p[i].y;
  out[2]=err; out[3]=0; out[4]=ok;
}

void execute(cudaStream_t stream, Job& j) {
  Arena arena{reinterpret_cast<Pixel*>(j.scratch->ptr),j.capacity,stream};
  size_t count = j.n;
  size_t bytes = count*(j.op==0 ? sizeof(State) : 5*sizeof(double));
  Workspace output(arena, bytes), points(arena, count*sizeof(Point));
  if (j.points) points.copy(j.points, count*sizeof(Point));
  auto p = j.points ? static_cast<Point*>(points.ptr) : nullptr;
  if (j.op==0) {
    output.copy(j.out, bytes);
    kalman<<<(j.n+127)/128,128,0,stream>>>(static_cast<State*>(output.ptr),p,j.n);
  } else if (j.op==1) {
    size_t pixels=size_t(j.w)*j.h;
    int side=2*j.radius+1, total=j.n*side*side;
    Workspace a(arena,pixels), b(arena,pixels), centers(arena,count*sizeof(Point));
    Workspace scores(arena,size_t(total)*sizeof(double));
    a.copy(j.a,pixels);
    b.copy(j.b,pixels);
    centers.copy(j.centers,count*sizeof(Point));
    auto q=static_cast<Point*>(centers.ptr);
    auto map=static_cast<double*>(scores.ptr);
    correlate<<<(total+255)/256,256,0,stream>>>(static_cast<Pixel*>(a.ptr),
      static_cast<Pixel*>(b.ptr),j.w,j.h,p,q,j.n,j.radius,j.extra,map);
    check(cudaGetLastError());
    selectPeaks<<<j.n,256,0,stream>>>(map,q,j.radius,j.extra,j.threshold,j.margin,
      static_cast<double*>(output.ptr));
  } else if (j.op==2) {
    size_t bytes=2*size_t(j.w)*j.h;
    Workspace a(arena,bytes),b(arena,bytes);
    auto left=pyramid(a,j.a,j.w,j.h,j.radius,j.extra);
    auto right=pyramid(b,j.b,j.w,j.h,j.radius,j.extra);
    flow<<<(j.n+3)/4,128,0,stream>>>(left,right,p,j.n,j.radius,j.threshold,
      static_cast<double*>(output.ptr));
  } else {
    throw std::runtime_error("Unknown tracking operation");
  }
  check(cudaGetLastError());
  check(cudaMemcpyAsync(j.out, output.ptr, bytes, cudaMemcpyDeviceToHost, stream));
  check(cudaStreamSynchronize(stream));
}
}
EXPORT int kiriscope_tracking_v1(void *state, tracking::Job *job) {
  auto stream = static_cast<Device*>(state)->stream;
  try {
    tracking::execute(stream,*job);
    return 0;
  } catch (const std::exception& e) {
    cudaStreamSynchronize(stream);
    std::snprintf(job->error,512,"%s",e.what());
    return 1;
  }
}
