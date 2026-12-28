// 16x16 output, shared 1-pixel halo for the vertical Gaussian + Sobel pass.
#ifndef __CUDACC__
groupshared int spatialTile[324];
#endif
FN float spatialWeight(int offset){
    int d=abs(offset);
    return d==0?0.3990502797f:d==1?0.2420362294f:d==2?0.0540055826f:0.0044330482f;
}
FN void spatial(uint gx,uint gy,uint lane,STUDIO_DST){
#ifdef __CUDACC__
    __shared__ int spatialTile[324];
#endif
    uint x=gx*16+lane%16,y=gy*16+lane/16;
    // Four grayscale bytes per transfer word, including across odd row widths.
    if(sobel==20 || sobel==21){
        if(x>=w||y>=h)return;
        uint k=y*w+x;
        if(sobel==20){
            dst[k]=((src[k/4]>>(8*(k%4)))&255u)*65793u;
        }else if(k<(w*h+3u)/4u){
            uint bits=0;
            for(uint j=0;j<4;j++)
                if(4*k+j<w*h)bits|=(src[4*k+j]&255u)<<(8*j);
            dst[k]=bits;
        }
        return;
    }
    if(sobel==17){
        if(x>=w||y>=h)return;
        float sum=0;
        for(int i=-3;i<=3;i++)sum+=spatialWeight(i)*intensity(int(x)+i,int(y));
        dst[y*w+x]=TO_UINT(sum);return;
    }
    for(uint t=lane;t<324;t+=256){
        int u=clamp(int(gx)*16+int(t%18)-1,0,int(w)-1);
        int v=clamp(int(gy)*16+int(t/18)-1,0,int(h)-1);
        float sum=0;
        for(int j=-3;j<=3;j++)
            sum+=spatialWeight(j)*TO_FLOAT(src[clamp(v+j,0,int(h)-1)*w+u]);
        spatialTile[t]=int(sum+0.5f);
    }
    LK_SYNC;
    if(x>=w||y>=h)return;
    int center=19+int(lane/16)*18+int(lane%16);
    int value=spatialTile[center];
    if(sobel==19){
        int dx=0,dy=0;
        for(int i=-1;i<=1;i++){
            int k=i==0?2:1;
            dx+=k*(spatialTile[center+18*i+1]-spatialTile[center+18*i-1]);
            dy+=k*(spatialTile[center+18+i]-spatialTile[center-18+i]);
        }
        value=min(255,int(sqrt(float(dx*dx+dy*dy))+0.5f));
    }
    dst[y*w+x]=(level==256u?uint(value):(uint(value)>level?255u:0u))*65793u;
}
