// One or two features per workgroup. Each set of 121 lanes covers the 11x11 window.
// Uniform control decisions are based on the same reduced sums in all lanes.
#ifdef __CUDACC__
#define LK_SYNC __syncthreads()
#define LK_SHARED __shared__
#else
#define LK_SYNC GroupMemoryBarrierWithGroupSync()
#define LK_SHARED groupshared
LK_SHARED float lx[256],ly[256],lz[256]; LK_SHARED int runningLK[2];
#endif
FN float lkByte(uint off,uint pos){
    return float((src[off+pos/4]>>((pos%4)*8))&255u);
}
FN float lkSample(uint off,uint stride,float x,float y){
    uint i=uint(y)*stride+uint(x);
    float fx=x-float(uint(x)),fy=y-float(uint(y));
    return (1-fy)*((1-fx)*lkByte(off,i)+fx*lkByte(off,i+1))+
           fy*((1-fx)*lkByte(off,i+stride)+fx*lkByte(off,i+stride+1));
}
FN bool lkInside(float x,float y,uint nx,uint ny){
    return x>=6 && y>=6 && x<float(nx)-7 && y<float(ny)-7;
}
FN void lkGroup(uint pointId,uint lane,STUDIO_DST){
#ifdef __CUDACC__
    LK_SHARED float lx[256],ly[256],lz[256]; LK_SHARED int runningLK[2];
#endif
    bool twin=sobel==13;
    uint part=twin?lane/128:0,baseLane=part*128;
    if(twin){pointId=pointId*2+part;lane%=128;}
    bool activePoint=pointId<src[0];
    if(!activePoint)pointId=0;
    uint outIdx=pointId*4;
    float startX=TO_FLOAT(src[20+pointId*2]),startY=TO_FLOAT(src[21+pointId*2]);
    float tx=startX,ty=startY,forwardX=startX,forwardY=startY;
    bool ok=true;
    int i=int(lane%11)-5,j=int(lane/11)-5;
    for(int passId=0;passId<2;passId++){
        float dx=0,dy=0;
        for(int lev=int(src[1])-1;lev>=0;lev--){
            uint k=4+4*lev,nx=src[k],ny=src[k+1];
            uint a=src[k+2+passId],b=src[k+3-passId];
            float scale=float(1u<<lev);
            float px=tx/scale,py=ty/scale;
            dx*=2;dy*=2;
            bool valid=lkInside(px,py,nx,ny);
            float gx=0,gy=0,v=0;
            if(twin){
                // Share 13x13 interpolated samples across center and gradient reads.
                for(uint ti=lane;ti<169;ti+=128){
                    float value=0;
                    if(valid)value=lkSample(a,nx,px+int(ti%13)-6,py+int(ti/13)-6);
                    if(ti<128)lx[baseLane+ti]=value;else ly[baseLane+ti-128]=value;
                }
                LK_SYNC;
                if(lane<121){
                    uint t=uint((j+6)*13+i+6);
#define TILE(z) (((z)<128)?lx[baseLane+((z)%128)]:ly[baseLane+((z)%128)])
                    gx=(TILE(t+1)-TILE(t-1))*0.5f;
                    gy=(TILE(t+13)-TILE(t-13))*0.5f;
                    v=TILE(t);
#undef TILE
                }
                LK_SYNC;
            }else if(valid && lane<121){
                float x=px+i,y=py+j;
                gx=(lkSample(a,nx,x+1,y)-lkSample(a,nx,x-1,y))*0.5f;
                gy=(lkSample(a,nx,x,y+1)-lkSample(a,nx,x,y-1))*0.5f;
                v=lkSample(a,nx,x,y);
            }
            float qx=px+dx,qy=py+dy,xx=0,xy=0,yy=0,det=0;
            bool converged=false,doneLK=false;
            for(int it=0;it<=30;it++){
                if(lane<128){
                    float diff=0;
                    if(!doneLK && it>0 && lane<121 && lkInside(qx,qy,nx,ny))
                        diff=v-lkSample(b,nx,qx+i,qy+j);
                    lx[baseLane+lane]=it==0?gx*gx:diff*gx;
                    ly[baseLane+lane]=it==0?gx*gy:diff*gy;
                    lz[baseLane+lane]=gy*gy;
                }
                LK_SYNC;
                for(uint stepSize=64;stepSize>0;stepSize>>=1){
                    if(lane<stepSize){
                        lx[baseLane+lane]+=lx[baseLane+lane+stepSize];ly[baseLane+lane]+=ly[baseLane+lane+stepSize];
                        if(it==0)lz[baseLane+lane]+=lz[baseLane+lane+stepSize];
                    }
                    LK_SYNC;
                }
                float bx=lx[baseLane],by=ly[baseLane],zz=lz[baseLane];
                LK_SYNC;
                if(it==0){
                    xx=bx;xy=by;yy=zz;det=xx*yy-xy*xy;
                    if(!valid || det<=(xx+yy)*121)doneLK=true;
                }else if(!doneLK){
                    float ux=(yy*bx-xy*by)/det,uy=(xx*by-xy*bx)/det;
                    qx+=ux;qy+=uy;
                    if(ux*ux+uy*uy<=0.0001f){
                        converged=lkInside(qx,qy,nx,ny);doneLK=true;
                    }
                }
                if(!lkInside(qx,qy,nx,ny))doneLK=true;
                if(twin){
                    if(lane==0)runningLK[part]=doneLK||!activePoint?0:1;
                    LK_SYNC;
                    bool stopLK=(runningLK[0]+runningLK[1])==0;
                    LK_SYNC;
                    if(stopLK)break;
                }else if(doneLK)break;
            }
            if(converged){dx=qx-px;dy=qy-py;}
            else if(lev==0)ok=false;
        }
        tx+=dx;ty+=dy;
        if(passId==0){forwardX=tx;forwardY=ty;}
    }
    if(lane==0 && activePoint){
        dst[outIdx]=TO_UINT(forwardX);dst[outIdx+1]=TO_UINT(forwardY);
        dst[outIdx+2]=TO_UINT(sqrt((tx-startX)*(tx-startX)+(ty-startY)*(ty-startY)));
        dst[outIdx+3]=TO_UINT(ok?1.0f:0.0f);
    }
}
