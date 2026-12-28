// One workgroup per feature. The first 121 lanes cover the 11x11 window.
// Uniform control decisions are based on the same reduced sums in all lanes.
#ifdef __CUDACC__
#define LK_SYNC __syncthreads()
#define LK_SHARED __shared__
#else
#define LK_SYNC GroupMemoryBarrierWithGroupSync()
#define LK_SHARED groupshared
LK_SHARED float lx[128],ly[128],lz[128];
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
    LK_SHARED float lx[128],ly[128],lz[128];
#endif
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
            if(valid && lane<121){
                float x=px+i,y=py+j;
                gx=(lkSample(a,nx,x+1,y)-lkSample(a,nx,x-1,y))*0.5f;
                gy=(lkSample(a,nx,x,y+1)-lkSample(a,nx,x,y-1))*0.5f;
                v=lkSample(a,nx,x,y);
            }
            float qx=px+dx,qy=py+dy,xx=0,xy=0,yy=0,det=0;
            bool converged=false;
            for(int it=0;it<=30;it++){
                if(lane<128){
                    float diff=0;
                    if(it>0 && lane<121 && lkInside(qx,qy,nx,ny))
                        diff=v-lkSample(b,nx,qx+i,qy+j);
                    lx[lane]=it==0?gx*gx:diff*gx;
                    ly[lane]=it==0?gx*gy:diff*gy;
                    lz[lane]=gy*gy;
                }
                LK_SYNC;
                for(uint stepSize=64;stepSize>0;stepSize>>=1){
                    if(lane<stepSize){
                        lx[lane]+=lx[lane+stepSize];ly[lane]+=ly[lane+stepSize];
                        if(it==0)lz[lane]+=lz[lane+stepSize];
                    }
                    LK_SYNC;
                }
                float bx=lx[0],by=ly[0],zz=lz[0];
                LK_SYNC;
                if(it==0){
                    xx=bx;xy=by;yy=zz;det=xx*yy-xy*xy;
                    if(!valid || det<=(xx+yy)*121)break;
                }else{
                    float ux=(yy*bx-xy*by)/det,uy=(xx*by-xy*bx)/det;
                    qx+=ux;qy+=uy;
                    if(ux*ux+uy*uy<=0.0001f){
                        converged=lkInside(qx,qy,nx,ny);break;
                    }
                }
                if(!lkInside(qx,qy,nx,ny))break;
            }
            if(converged){dx=qx-px;dy=qy-py;}
            else if(lev==0)ok=false;
        }
        tx+=dx;ty+=dy;
        if(passId==0){forwardX=tx;forwardY=ty;}
    }
    if(lane==0){
        dst[outIdx]=TO_UINT(forwardX);dst[outIdx+1]=TO_UINT(forwardY);
        dst[outIdx+2]=TO_UINT(sqrt((tx-startX)*(tx-startX)+(ty-startY)*(ty-startY)));
        dst[outIdx+3]=TO_UINT(ok?1.0f:0.0f);
    }
}
