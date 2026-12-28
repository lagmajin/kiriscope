#pragma once
// One block per query. Minimize packed (cost, raster index) to preserve CPU ties.
__global__ void matchPatch(const unsigned char* a,const unsigned char* b,int w,int h,int4* rows,int perPair=0){
    if(perPair){
        size_t offset=size_t(blockIdx.x/perPair)*w*h;
        a+=offset;b+=offset;
    }
    int4 p=rows[blockIdx.x];
    if(p.x<3||p.y<3||p.x>=w-3||p.y>=h-3||p.z<7||p.w<7||p.z>=w-7||p.w>=h-7)return;
    __shared__ int best;
    int t=threadIdx.x;
    if(!t) best=0x7fffffff;
    __syncthreads();
    int i=t%9-4,j=t/9-4;
    int e=12*(abs(i)+abs(j));
    for(int y=-3;y<=3;++y)for(int x=-3;x<=3;++x)if(x||y)
        e+=min(40,abs(int(b[(p.y+y)*w+p.x+x])-a[(p.w+j+y)*w+p.z+i+x]));
    atomicMin(&best,e*128+t);
    __syncthreads();
    if(!t){
        int k=best%128;
        rows[blockIdx.x]=make_int4(p.x,p.y,p.z+k%9-4,p.w+k/9-4);
    }
}
struct MatchPool {
    void *ptr=nullptr;
    size_t capacity=0;
    ~MatchPool(){if(ptr)cudaFree(ptr);}
    void reserve(size_t bytes){
        if(capacity>=bytes)return;
        if(ptr){check(cudaFree(ptr));ptr=nullptr;capacity=0;}
        check(cudaMalloc(&ptr,bytes));
        capacity=bytes;
    }
};
EXPORT int kiriParallax(const unsigned char* prev,const unsigned char* cur,int w,int h,int4* rows,int count){
    if(!prev||!cur||!rows||w<15||h<15||count<=0||w>0x7fffffff/h)return 1;
    try{
        size_t n=size_t(w)*h,s=size_t(count)*sizeof(int4);
        static thread_local MatchPool pool;
        pool.reserve(s+2*n);
        auto q=static_cast<int4*>(pool.ptr);
        auto a=reinterpret_cast<unsigned char*>(q+count);
        auto b=a+n;
        check(cudaMemcpy(a,prev,n,cudaMemcpyHostToDevice));
        check(cudaMemcpy(b,cur,n,cudaMemcpyHostToDevice));
        check(cudaMemcpy(q,rows,s,cudaMemcpyHostToDevice));
        matchPatch<<<count,81>>>((unsigned char*)a,(unsigned char*)b,w,h,(int4*)q);
        check(cudaGetLastError());
        check(cudaMemcpy(rows,q,s,cudaMemcpyDeviceToHost));
        return 0;
    }catch(...){return 1;}
}

EXPORT int kiriResident(const unsigned char* frames,int w,int h,int length,int4* rows,int count){
    if(!frames||!rows||w<15||h<15||length<2||count<=0||count%(length-1)||w>0x7fffffff/h)return 1;
    try{
        size_t n=size_t(w)*h,s=size_t(count)*sizeof(int4);
        static thread_local MatchPool pool;
        pool.reserve(s+length*n);
        auto q=static_cast<int4*>(pool.ptr);
        auto a=reinterpret_cast<unsigned char*>(q+count);
        check(cudaMemcpy(a,frames,n*length,cudaMemcpyHostToDevice));
        check(cudaMemcpy(q,rows,s,cudaMemcpyHostToDevice));
        matchPatch<<<count,81>>>(a,a+n,w,h,q,count/(length-1));
        check(cudaGetLastError());
        check(cudaMemcpy(rows,q,s,cudaMemcpyDeviceToHost));
        return 0;
    }catch(...){return 1;}
}
