// Packed RGB8 and RGBA8 frames, exact byte lookup composition.
namespace video {
using Byte = unsigned char;
struct Table { Byte map[4][256]; };
struct Job {
  int op,w,h,c;
  Buffer *frame, *scratch, *history;
  Byte *host;
  Table lut;
  int mapped, radius, straight, blend;
  float weights[33];
  char error[512];
};
static_assert(offsetof(Job,error)==1220);
template<int C>
__device__ void transform(Byte *p,const Table& t) {
  #pragma unroll
  for(int k=0;k<C;++k) p[k]=t.map[k][p[k]];
}
template<int C>
__global__ void grade(Byte *data,int n,Table t) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) transform<C>(data+C*i,t);
}
struct Kernel { float w[33]; };
__device__ void accumulate(float4& sum,float4 value,float w) {
  sum.x+=value.x*w; sum.y+=value.y*w;
  sum.z+=value.z*w; sum.w+=value.w*w;
}
__device__ Byte quant(float v) {
  return Byte(fminf(255.f,fmaxf(0.f,v+0.5f)));
}
template<int C>
__global__ void horizontal(const Byte *data,float4 *tmp,int w,int h,
                           Kernel weights,int radius,Table lut,bool mapped,bool straight) {
  // 32 output pixels per row, at most 32 halo pixels on either side.
  __shared__ float4 tile[8][96];
  int base=blockIdx.x*32, lane=threadIdx.x, row=threadIdx.y;
  int y=blockIdx.y*8+row;
  for (int i=lane;i<32+2*radius;i+=32) {
    int x=min(w-1,max(0,base+i-radius));
    const Byte *p=data+C*(min(y,h-1)*w+x);
    float v[4]={0,0,0,255};
    #pragma unroll
    for(int k=0;k<C;++k) v[k]=mapped?lut.map[k][p[k]]:p[k];
    float s=straight?v[3]/255.f:1.f;
    tile[row][i]=make_float4(v[0]*s,v[1]*s,v[2]*s,v[3]);
  }
  __syncthreads();
  if(base+lane>=w || y>=h) return;
  float4 sum{};
  for(int j=-radius;j<=radius;++j)
    accumulate(sum,tile[row][lane+radius+j],weights.w[abs(j)]);
  tmp[y*w+base+lane]=sum;
}
// A negative weight seeds the history on the first frame or after a cut.
template<int C>
__device__ void mixHistory(Byte *p,Byte *history,int blend) {
  #pragma unroll
  for(int k=0;k<C;++k) {
    int v=p[k];
    if (blend>=0) v=((256-blend)*v+blend*history[k]+128)>>8;
    history[k]=p[k]=Byte(v);
  }
}
template<int C>
__global__ void vertical(const float4 *tmp,Byte *data,int w,int h,
                         Kernel weights,int radius,bool straight,Byte *history,int blend) {
  int x=blockIdx.x*32+threadIdx.x, y=blockIdx.y*8+threadIdx.y;
  if(x>=w || y>=h) return;
  float4 sum{};
  for(int j=-radius;j<=radius;++j)
    accumulate(sum,tmp[min(h-1,max(0,y+j))*w+x],weights.w[abs(j)]);
  auto p=data+C*(y*w+x);
  float s=straight?(sum.w>=.5f?255.f/sum.w:0.f):1.f;
  p[0]=quant(sum.x*s); p[1]=quant(sum.y*s); p[2]=quant(sum.z*s);
  if(C==4) p[3]=quant(sum.w);
  if(history) mixHistory<C>(p,history+C*(y*w+x),blend);
}
template<int C>
void blur(cudaStream_t stream,Job& j,Byte *data) {
  Kernel weights{};
  for(int i=0;i<=j.radius;++i) weights.w[i]=j.weights[i];
  auto tmp=reinterpret_cast<float4*>(j.scratch->ptr);
  dim3 grid((j.w+31)/32,(j.h+7)/8);
  horizontal<C><<<grid,dim3(32,8),0,stream>>>(data,tmp,j.w,j.h,weights,j.radius,
                                              j.lut,j.mapped,j.straight);
  check(cudaGetLastError());
  auto history=j.op>=5?reinterpret_cast<Byte*>(j.history->ptr):nullptr;
  vertical<C><<<grid,dim3(32,8),0,stream>>>(tmp,data,j.w,j.h,weights,j.radius,j.straight,
                                            history,j.blend);
  check(cudaGetLastError());
}

template<int C>
__global__ void temporal(Byte *data,Byte *history,int n,int blend,Table lut,bool mapped) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=n) return;
  auto p=data+C*i;
  if (mapped) transform<C>(p,lut);
  mixHistory<C>(p,history+C*i,blend);
}
void run(cudaStream_t stream,Job& j) {
  auto data=reinterpret_cast<Byte*>(j.frame->ptr);
  int n=j.w*j.h;
  if(j.op==0) check(cudaMemcpyAsync(data,j.host,size_t(n)*j.c,cudaMemcpyHostToDevice,stream));
  else if(j.op==1) check(cudaMemcpyAsync(j.host,data,size_t(n)*j.c,cudaMemcpyDeviceToHost,stream));
  else if(j.op==2) {
    if(j.c==4) grade<4><<<(n+255)/256,256,0,stream>>>(data,n,j.lut);
    else grade<3><<<(n+255)/256,256,0,stream>>>(data,n,j.lut);
    check(cudaGetLastError());
  } else if(j.op==3 || j.op==5 || j.op==6) {
    if(j.c==4) blur<4>(stream,j,data);
    else blur<3>(stream,j,data);
    if(j.op==6)check(cudaMemcpyAsync(j.host,data,size_t(n)*j.c,cudaMemcpyDeviceToHost,stream));
  } else if(j.op==4) {
    auto prev=reinterpret_cast<Byte*>(j.history->ptr);
    if (j.c==4) temporal<4><<<(n+255)/256,256,0,stream>>>(data,prev,n,j.blend,j.lut,j.mapped);
    else temporal<3><<<(n+255)/256,256,0,stream>>>(data,prev,n,j.blend,j.lut,j.mapped);
    check(cudaGetLastError());
  } else throw std::runtime_error("Unknown video operation");
  check(cudaStreamSynchronize(stream));
}
}
EXPORT int kiriscope_video_v1(void *state,video::Job *job) {
  auto stream=static_cast<Device*>(state)->stream;
  try {
    video::run(stream,*job);
    return 0;
  } catch(const std::exception& e) {
    cudaStreamSynchronize(stream);
    std::snprintf(job->error,512,"%s",e.what());
    return 1;
  }
}

namespace video {
// Only frame and pinned I/O are doubled. The ordered compute stream owns
// history and scratch until all queued kernels have completed.
struct Queue {
  struct Slot {
    Byte *in=nullptr,*out=nullptr;
    Buffer *frame=nullptr;
    cudaEvent_t uploaded=nullptr,computed=nullptr,done=nullptr;
    ~Slot(){
      if(done)cudaEventDestroy(done);
      if(computed)cudaEventDestroy(computed);
      if(uploaded)cudaEventDestroy(uploaded);
      if(out)cudaFreeHost(out);
      if(in)cudaFreeHost(in);
      delete frame;
    }
  } slots[2];
  cudaStream_t upload=nullptr,compute=nullptr,download=nullptr;
  Job j{};
  size_t bytes=0;
  unsigned head=0,count=0;
  bool first=true;
  void init(int w,int h,int c,int radius,const float* weights){
    bytes=size_t(w)*h*c;
    j.w=w;j.h=h;j.c=c;j.op=5;j.radius=radius;
    for(int i=0;i<=radius;i++)j.weights[i]=weights[i];
    check(cudaStreamCreateWithFlags(&upload,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));
    check(cudaStreamCreateWithFlags(&download,cudaStreamNonBlocking));
    j.scratch=new Buffer(size_t(w)*h*sizeof(float4));
    j.history=new Buffer(bytes);
    for(auto& s:slots){
      s.frame=new Buffer(bytes);
      check(cudaMallocHost(&s.in,bytes));check(cudaMallocHost(&s.out,bytes));
      check(cudaEventCreateWithFlags(&s.uploaded,cudaEventDisableTiming));
      check(cudaEventCreateWithFlags(&s.computed,cudaEventDisableTiming));
      check(cudaEventCreateWithFlags(&s.done,cudaEventDisableTiming));
    }
  }
  ~Queue(){
    for(auto stream:{upload,compute,download})if(stream){
      cudaStreamSynchronize(stream);cudaStreamDestroy(stream);
    }
    delete j.history;delete j.scratch;
  }
  void submit(const Byte* src,int blend,Byte* target=nullptr){
    auto& s=slots[(head+count)%2];
    if(!target){memcpy(s.in,src,bytes);src=s.in;}
    check(cudaMemcpyAsync(s.frame->ptr,src,bytes,cudaMemcpyHostToDevice,upload));
    check(cudaEventRecord(s.uploaded,upload));
    check(cudaStreamWaitEvent(compute,s.uploaded,0));
    j.frame=s.frame;j.blend=first?-1:blend;
    auto data=reinterpret_cast<Byte*>(s.frame->ptr);
    if(j.c==4)blur<4>(compute,j,data);else blur<3>(compute,j,data);
    check(cudaEventRecord(s.computed,compute));
    check(cudaStreamWaitEvent(download,s.computed,0));
    check(cudaMemcpyAsync(target?target:s.out,s.frame->ptr,bytes,cudaMemcpyDeviceToHost,download));
    check(cudaEventRecord(s.done,download));
    first=false;count++;
  }
};
}
EXPORT video::Queue* kiri_queue_open(int w,int h,int c,int radius,const float* weights){
  if(w<=0||h<=0||int64_t(w)*h>(1<<25)||h>65535*8||(c!=3&&c!=4)||radius<1||radius>32||!weights)return nullptr;
  video::Queue* q=nullptr;
  try{q=new video::Queue;q->init(w,h,c,radius,weights);return q;}
  catch(...){delete q;return nullptr;}
}
EXPORT int kiri_queue_submit(video::Queue* q,const unsigned char* src,int blend){
  if(!q||!src||q->count>=2||blend< -1||blend>256)return -1;
  try{q->submit(src,blend);return 0;}catch(...){return -2;}
}
EXPORT int kiri_queue_receive(video::Queue* q,unsigned char* dst,int wait){
  if(!q||!q->count||!dst)return -1;
  auto& s=q->slots[q->head];
  auto rc=wait?cudaEventSynchronize(s.done):cudaEventQuery(s.done);
  if(rc==cudaErrorNotReady)return 1;
  if(rc!=cudaSuccess)return -2;
  memcpy(dst,s.out,q->bytes);q->head^=1;q->count--;
  return 0;
}
EXPORT void kiri_queue_close(video::Queue* q){delete q;}

EXPORT unsigned char* kiri_video_pin(size_t bytes){
  unsigned char* p=nullptr;
  return cudaMallocHost(&p,bytes)==cudaSuccess?p:nullptr;
}
EXPORT void kiri_video_unpin(unsigned char* p){cudaFreeHost(p);}
EXPORT int kiri_video_batch(video::Queue* q,const unsigned char* src,unsigned char* dst,int n,int blend,int cut){
  if(!q||q->count||!src||!dst||n<=0||blend<0||blend>256)return -1;
  try{
    for(int i=0;i<n;++i){
      // Reuse a frame only after its previous download. Host buffers are
      // disjoint, so this dependency can stay entirely on the device.
      if(i>=2)check(cudaStreamWaitEvent(q->upload,q->slots[q->head].done,0));
      q->submit(src+i*q->bytes,!i&&cut?-1:blend,dst+i*q->bytes);
      q->count=0;q->head^=1;
    }
    check(cudaStreamSynchronize(q->download));
    return 0;
  }catch(...){return -2;}
}
