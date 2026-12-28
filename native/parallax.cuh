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
    bool adaptive=false;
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

// Match both the last local patch and the fixed first-frame reference.
__global__ void anchoredPatch(const unsigned char* ref,const unsigned char* prev,
                              const unsigned char* cur,int w,int h,int4* rows,int mode){
    int k=blockIdx.x,t=threadIdx.x;
    int4 p=rows[k],seed=rows[k+gridDim.x];
    int span=mode==2?15:9;
    int x=p.x+t%span-span/2,y=p.y+t/span-span/2;
    int error=0,anchor=0;
    auto inside=[=](int a,int b){return a>=3&&a<w-3&&b>=3&&b<h-3;};
    bool valid=inside(seed.x,seed.y)&&inside(p.x,p.y)&&inside(x,y);
    if(valid)for(int j=-3;j<=3;j++)for(int i=-3;i<=3;i++){
        int v=cur[(y+j)*w+x+i];
        error+=min(40,abs(v-int(prev[(p.y+j)*w+p.x+i])));
        anchor+=min(60,abs(v-int(ref[(seed.y+j)*w+seed.x+i])));
    }
    __shared__ int best;
    if(!t)best=INT_MAX;
    __syncthreads();
    int cost=mode==2?error+min(anchor,1100)/6+6*(abs(x-p.x)+abs(y-p.y)):
        (p.z?error:0)+anchor/(mode?6:2)+12*(abs(x-p.x)+abs(y-p.y));
    if(valid)atomicMin(&best,cost*256+t);
    __syncthreads();
    if(best==INT_MAX){
        if(!t)rows[k]=make_int4(p.x,p.y,0,2940);
    }else if(t==best%256){
        if(mode==2)rows[k]=make_int4(x,y,int(anchor<=49*24||error<=49*18),anchor);
        else rows[k]=(anchor<=49*24||(mode&&error<=49*14))?make_int4(x,y,1,anchor):make_int4(p.x,p.y,0,anchor);
    }
}
__global__ void adaptivePatch(const unsigned char* ref,const unsigned char* prev,
        const unsigned char* cur,int w,int h,int4* rows,unsigned char* memory,bool init,int mode){
    int k=blockIdx.x,t=threadIdx.x;
    auto p=rows[k],seed=rows[k+gridDim.x];
    __syncthreads();
    auto inside=[=](int x,int y){return x>=3&&x<w-3&&y>=3&&y<h-3;};
    if(!inside(seed.x,seed.y)){
        if(!t)rows[k]=make_int4(p.x,p.y,0,2940);
        return;
    }
    auto patch=memory+size_t(k)*49;
    if(init){
        if(!t)rows[k+gridDim.x]=make_int4(seed.x,seed.y,0,0);
        if(t<49)patch[t]=ref[(seed.y+t/7-3)*w+seed.x+t%7-3];
        return;
    }
    int span=p.z?(mode==8?21:15):(mode>=5&&mode<=8?49:31);
    int cx=p.x,cy=p.y;
    if(!p.z&&mode>=4){
        cx=max(3,min(w-4,p.x+__float2int_rn(seed.z/16.f)));
        cy=max(3,min(h-4,p.y+__float2int_rn(seed.w/16.f)));
    }
    __shared__ int best;
    if(!t)best=INT_MAX;
    __syncthreads();
    int local=INT_MAX;
    for(int j=t;j<span*span;j+=blockDim.x){
        int dx=j%span-span/2,dy=j/span-span/2;
        int x=cx+dx,y=cy+dy;
        if(!inside(x,y))continue;
        int recent=0,first=0,learned=0;
        for(int b=-3;b<=3;b++)for(int a=-3;a<=3;a++){
            int v=cur[(y+b)*w+x+a];
            recent+=min(40,abs(v-int(prev[(p.y+b)*w+p.x+a])));
            first+=min(60,abs(v-int(ref[(seed.y+b)*w+seed.x+a])));
            learned+=min(60,abs(v-int(patch[(b+3)*7+a+3])));
        }
        int cost=p.z?recent+min(learned,1100)/5+6*(abs(dx)+abs(dy)):
            min(first,learned)+3*(abs(dx)+abs(dy));
        if(mode==13&&p.z)cost=recent+min(learned,1100)/3+6*(abs(dx)+abs(dy));
        if(mode==14&&p.z)cost=recent+min(learned,1100)/8+4*(abs(dx)+abs(dy));
        if(mode>=15&&p.z){
            int penalty=mode==19?11:mode==20?13:mode==21?16:mode==22?20:mode==23?8:mode==24?10:mode==25?12:9;
            cost=recent+min(learned,1100)/5+penalty*(abs(dx)+abs(dy));
        }
        if(!p.z&&mode>=16){
            // Re-rank using the weaker reference as corroboration.
            int disagreement=abs(first-learned);
            if(mode>=26&&mode<=28)cost+=(mode==26?-2:mode==27?3:6)*(abs(dx)+abs(dy));
            cost+=disagreement/(mode==16||mode>=19?8:mode==17?4:2);
        }
        if(mode==10&&p.z)cost+=min(first,1000)/8;
        if(!p.z&&mode>=7&&mode<=8){
            // Coarse context outside the 7x7 core penalizes accidental local matches.
            int context=0;
            for(int b=-9;b<=9;b+=3)for(int a=-9;a<=9;a+=3){
                if(abs(a)<=3&&abs(b)<=3)continue;
                int sx=min(w-1,max(0,seed.x+a)),sy=min(h-1,max(0,seed.y+b));
                int tx=min(w-1,max(0,x+a)),ty=min(h-1,max(0,y+b));
                context+=min(48,abs(int(cur[ty*w+tx])-ref[sy*w+sx]));
            }
            cost+=context/3;
        }
        if(!p.z&&mode>=6)cost+=12*max(0,max(abs(dx),abs(dy))-15);
        local=min(local,cost*4096+j);
    }
    atomicMin(&best,local);
    __syncthreads();
    if(!t){
        int x=cx+best%4096%span-span/2,y=cy+best%4096/span-span/2;
        int recent=0,learned=0,first=0;
        for(int i=0;i<49;i++){
            int a=i%7-3,b=i/7-3,v=cur[(y+b)*w+x+a];
            recent+=min(40,abs(v-int(prev[(p.y+b)*w+p.x+a])));
            first+=min(60,abs(v-int(ref[(seed.y+b)*w+seed.x+a])));
            learned+=min(60,abs(v-int(patch[i])));
        }
        bool ok=min(first,learned)<=49*(p.z?24:(mode>=13?19:mode>=11?16:mode>=9?24:19))||(p.z&&recent<=49*(mode==12?16:mode==29?20:mode==30?22:mode==31?24:mode==32?15:18));
        if(ok&&p.z&&recent<49*10&&learned<49*20)
            for(int i=0;i<49;i++)patch[i]=(3*patch[i]+cur[(y+i/7-3)*w+x+i%7-3]+2)/4;
        if(mode>=4){
            int vx=ok&&p.z?(seed.z+16*(x-p.x))/2:seed.z*3/4;
            int vy=ok&&p.z?(seed.w+16*(y-p.y))/2:seed.w*3/4;
            rows[k+gridDim.x]=make_int4(seed.x,seed.y,vx,vy);
        }
        rows[k]=make_int4(ok?x:cx,ok?y:cy,int(ok),learned);
    }
}
static int anchorImpl(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count,int mode){
    if(!state)return -1;
    if(!pixels){delete *state;*state=nullptr;return 0;}
    if(count<=0||count>INT_MAX/2||w<15||h<15||w>INT_MAX/h)return -1;
    try{
        const size_t n=size_t(w)*h,s=size_t(count)*sizeof(int4);
        bool first=!*state;
        if(first){
            if(!rows)return -1;
            for(int i=0;i<count;i++)
                if(rows[i].x<0||rows[i].x>=w||rows[i].y<0||rows[i].y>=h)return -1;
            *state=new PatchRing();
            auto& r=**state;
            r.width=w;r.height=h;r.count=count;
            r.adaptive=mode>=3;
            r.storage.reserve(3*n+2*s+(mode>=3?size_t(count)*49:0));
        }
        auto& r=**state;
        if(r.width!=w||r.height!=h||r.count!=count||r.adaptive!=(mode>=3))return -1;
        auto q=static_cast<int4*>(r.storage.ptr);
        auto ref=reinterpret_cast<unsigned char*>(q+2*count);
        auto prev=r.next?ref+n:ref+2*n;
        auto cur=r.next?ref+2*n:ref+n;
        check(cudaMemcpy(cur,pixels,n,cudaMemcpyHostToDevice));
        r.next=!r.next;
        if(first){
            check(cudaMemcpy(q,rows,s,cudaMemcpyHostToDevice));
            check(cudaMemcpy(q+count,q,s,cudaMemcpyDeviceToDevice));
            check(cudaMemcpy(ref,cur,n,cudaMemcpyDeviceToDevice));
            if(mode>=3){
                adaptivePatch<<<count,256>>>(ref,prev,cur,w,h,q,ref+3*n,true,mode);
                check(cudaGetLastError());
            }
            return 0;
        }
        if(mode>=3)adaptivePatch<<<count,256>>>(ref,prev,cur,w,h,q,ref+3*n,false,mode);
        else anchoredPatch<<<count,(mode==2?225:81)>>>(ref,prev,cur,w,h,q,mode);
        check(cudaGetLastError());
        if(rows)check(cudaMemcpy(rows,q,s,cudaMemcpyDeviceToHost));
        return 1;
    }catch(...){delete *state;*state=nullptr;return -1;}
}

EXPORT int kiriAnchorStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,false);
}
EXPORT int kiriSoftAnchorStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,true);
}

EXPORT int kiriWideAnchorStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,2);
}

EXPORT int kiriAdaptiveStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,3);
}

EXPORT int kiriPredictStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,4);
}
EXPORT int kiriSearchStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,5);
}

EXPORT int kiriWeightedSearchStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,6);
}

EXPORT int kiriContextStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,7);
}
EXPORT int kiriContextWideStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,8);
}

EXPORT int kiriRetryStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,9);
}
EXPORT int kiriRetryAnchorStream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,10);
}

EXPORT int kiriStrict11Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,11);
}

EXPORT int kiriStrict12Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,12);
}


EXPORT int kiriMotion13Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,13);
}

EXPORT int kiriMotion14Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,14);
}

EXPORT int kiriMotion15Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,15);
}

EXPORT int kiriConsensus16Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,16);
}

EXPORT int kiriConsensus17Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,17);
}

EXPORT int kiriConsensus18Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,18);
}

EXPORT int kiriDamped19Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,19);
}

EXPORT int kiriDamped20Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,20);
}

EXPORT int kiriDamped21Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,21);
}

EXPORT int kiriDamped22Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,22);
}


EXPORT int kiriDamped23Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,23);
}

EXPORT int kiriDamped24Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,24);
}

EXPORT int kiriDamped25Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,25);
}

EXPORT int kiriDamped26Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,26);
}

EXPORT int kiriDamped27Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,27);
}

EXPORT int kiriDamped28Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,28);
}


EXPORT int kiriRecent29Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,29);
}

EXPORT int kiriRecent30Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,30);
}

EXPORT int kiriRecent31Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,31);
}

EXPORT int kiriRecent32Stream(PatchRing** state,const unsigned char* pixels,int w,int h,int4* rows,int count){
    return anchorImpl(state,pixels,w,h,rows,count,32);
}
