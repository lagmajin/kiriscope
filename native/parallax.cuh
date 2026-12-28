#pragma once
// One block per query. Minimize packed (cost, raster index) to preserve CPU ties.
__global__ void matchPatch(const unsigned char* a,const unsigned char* b,int w,int h,int4* rows,int perPair=0,bool warpMin=false,short4* smallRows=nullptr,short2* result=nullptr,bool follow=false){
    if(perPair){
        size_t offset=size_t(blockIdx.x/perPair)*w*h;
        a+=offset;b+=offset;
    }
    int4 p;
    if(smallRows){
        short4 r=smallRows[blockIdx.x];
        p=make_int4(r.x,r.y,r.z,r.w);
    }else p=rows[blockIdx.x];
    if(p.x<3||p.y<3||p.x>=w-3||p.y>=h-3||p.z<7||p.w<7||p.z>=w-7||p.w>=h-7){
        if(result&&!threadIdx.x)result[blockIdx.x]=make_short2(-1,-1);
        return;
    }
    __shared__ int best;
    int t=threadIdx.x;
    if(!t) best=0x7fffffff;
    __syncthreads();
    int i=t%9-4,j=t/9-4;
    int e=12*(abs(i)+abs(j));
    for(int y=-3;y<=3;++y)for(int x=-3;x<=3;++x)if(x||y)
        e+=min(40,abs(int(b[(p.y+y)*w+p.x+x])-a[(p.w+j+y)*w+p.z+i+x]));
    int packed=e*128+t;
#if __CUDA_ARCH__ >= 800
    if(warpMin){
        int v=__reduce_min_sync(__activemask(),packed);
        if(!(t%32))atomicMin(&best,v);
    }else
#endif
    atomicMin(&best,packed);
    __syncthreads();
    if(!t){
        int k=best%128;
        p.z+=k%9-4;p.w+=k/9-4;
        if(follow){p.x=p.z;p.y=p.w;}
        if(result)result[blockIdx.x]=make_short2(p.z,p.w);
        else if(smallRows)smallRows[blockIdx.x]=make_short4(p.x,p.y,p.z,p.w);
        else rows[blockIdx.x]=p;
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

#include <vector>
struct PatchRing {
    std::vector<short4> packed;
    std::vector<short2> answers;
    MatchPool storage;
    unsigned char* pinned=nullptr;
    ~PatchRing(){if(pinned)cudaFreeHost(pinned);}
    int width=0,height=0,count=0;
    bool next=false;
};
static int streamImpl(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count,bool fast,bool compact=false,bool device=false){
    if(!state)return -1;
    if(!pixels){delete *state;*state=nullptr;return 0;}
    if(!rows||count<=0||w<15||h<15||w>0x7fffffff/h)return -1;
    try{
        const size_t n=size_t(w)*h,s=size_t(count)*sizeof(int4);
        bool first=!*state;
        if(device&&(w>32767||h>32767))return -1;
        if(compact){
            if(w>32767||h>32767)return -1;
            for(int i=0;i<count&&!first;i++){
                auto r=rows[i];
                if(short(r.x)!=r.x||short(r.y)!=r.y||short(r.z)!=r.z||short(r.w)!=r.w)return -1;
            }
        }
        if(first)*state=new PatchRing();
        auto& ring=**state;
        if(first){
            ring.width=w;ring.height=h;ring.count=count;
            ring.storage.reserve(2*n+s+(device?s/4:0));
            if(device)ring.answers.resize(count);
            if(compact)ring.packed.resize(count);
            if(fast)check(cudaMallocHost(&ring.pinned,n+s));
        }
        if(ring.width!=w||ring.height!=h||ring.count!=count)return -1;
        auto q=static_cast<int4*>(ring.storage.ptr);
        if(device!=(ring.answers.size()!=0))return -1;
        auto results=reinterpret_cast<short2*>(q+count);
        auto a=reinterpret_cast<unsigned char*>(results+(device?count:0));
        auto cur=ring.next?a+n:a;
        auto prev=ring.next?a:a+n;
        if(fast){
            if(!ring.pinned)return -1;
            memcpy(ring.pinned,pixels,n);
            memcpy(ring.pinned+n,rows,s);
            check(cudaMemcpyAsync(cur,ring.pinned,n,cudaMemcpyHostToDevice));
        }else check(cudaMemcpy(cur,pixels,n,cudaMemcpyHostToDevice));
        ring.next=!ring.next;
        if(first){if(fast)check(cudaStreamSynchronize(nullptr));return 0;}
        if(compact){
            if(ring.packed.size()!=size_t(count))return -1;
            auto buf=ring.packed.data();
            for(int i=0;i<count;i++){
                auto r=rows[i];
                buf[i]=make_short4(r.x,r.y,r.z,r.w);
            }
            check(cudaMemcpy(q,buf,s/2,cudaMemcpyHostToDevice));
            matchPatch<<<count,81>>>(prev,cur,w,h,nullptr,0,true,reinterpret_cast<short4*>(q));
            check(cudaGetLastError());
            check(cudaMemcpy(buf,q,s/2,cudaMemcpyDeviceToHost));
            for(int i=0;i<count;i++){rows[i].z=buf[i].z;rows[i].w=buf[i].w;}
            return 1;
        }
        if(device){
            check(cudaMemcpy(q,rows,s,cudaMemcpyHostToDevice));
            matchPatch<<<count,81>>>(prev,cur,w,h,q,0,true,nullptr,results);
            check(cudaGetLastError());
            check(cudaMemcpy(ring.answers.data(),results,s/4,cudaMemcpyDeviceToHost));
            for(int i=0;i<count;i++){
                if(ring.answers[i].x<0)continue;
                rows[i].z=ring.answers[i].x;
                rows[i].w=ring.answers[i].y;
            }
            return 1;
        }
        if(fast)check(cudaMemcpyAsync(q,ring.pinned+n,s,cudaMemcpyHostToDevice));
        else check(cudaMemcpy(q,rows,s,cudaMemcpyHostToDevice));
        matchPatch<<<count,81>>>(prev,cur,w,h,q,0,fast);
        check(cudaGetLastError());
        if(fast){
            check(cudaMemcpyAsync(ring.pinned,q,s,cudaMemcpyDeviceToHost));
            check(cudaStreamSynchronize(nullptr));
            memcpy(rows,ring.pinned,s);
        }else check(cudaMemcpy(rows,q,s,cudaMemcpyDeviceToHost));
        return 1;
    }catch(...){delete *state;*state=nullptr;return -1;}
}

EXPORT int kiriPatchStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return streamImpl(state,pixels,w,h,rows,count,false);
}
EXPORT int kiriWarpStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return streamImpl(state,pixels,w,h,rows,count,true);
}

EXPORT int kiriShortStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return streamImpl(state,pixels,w,h,rows,count,false,true);
}

EXPORT int kiriDeviceStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return streamImpl(state,pixels,w,h,rows,count,false,false,true);
}


// First call seeds persistent query rows. Later calls optionally read a snapshot.
EXPORT int kiriFollowStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    if(!state)return -1;
    if(!pixels){delete *state;*state=nullptr;return 0;}
    if(count<=0||w<15||h<15||w>0x7fffffff/h)return -1;
    try{
        const size_t n=size_t(w)*h,s=size_t(count)*sizeof(int4);
        bool first=!*state;
        if(first){
            if(!rows)return -1;
            *state=new PatchRing();
            auto& ring=**state;
            ring.width=w;ring.height=h;ring.count=count;
            ring.storage.reserve(2*n+s);
            check(cudaMemcpy(ring.storage.ptr,rows,s,cudaMemcpyHostToDevice));
        }
        auto& ring=**state;
        if(ring.width!=w||ring.height!=h||ring.count!=count)return -1;
        auto q=static_cast<int4*>(ring.storage.ptr);
        auto a=reinterpret_cast<unsigned char*>(q+count);
        auto cur=ring.next?a+n:a;
        auto prev=ring.next?a:a+n;
        check(cudaMemcpy(cur,pixels,n,cudaMemcpyHostToDevice));
        ring.next=!ring.next;
        if(first)return 0;
        matchPatch<<<count,81>>>(cur,prev,w,h,q,0,true,nullptr,nullptr,true);
        check(cudaGetLastError());
        if(rows)check(cudaMemcpy(rows,q,s,cudaMemcpyDeviceToHost));
        return 1;
    }catch(...){delete *state;*state=nullptr;return -1;}
}
