// Control buffer: 20 LK header words, then packed grayscale input.
// The destination keeps points and two disjoint pyramid slots.
FN void buildScale(uint pos,STUDIO_DST){
    uint k=4+(sobel-9)*4,slot=src[3];
    uint nx=src[k],ny=src[k+1],idx=src[k+2+slot];
    if(pos<20)dst[pos]=src[pos];
    if(pos*4>=nx*ny)return;
    if(k==4){dst[idx+pos]=src[20+pos];return;}
    uint sx=src[k-4],sy=src[k-3],old=src[k-2+slot];
    uint packed=0;
    for(uint c=0;c<4;c++){
        uint p=4*pos+c;
        if(p>=nx*ny)break;
        int x=int(2*(p%nx)),y=int(2*(p/nx));
        float sum=0;
        for(int j=-3;j<=3;j++){
            float row=0;
            for(int i=-3;i<=3;i++){
                uint t=uint(clamp(y+j,0,int(sy)-1))*sx+uint(clamp(x+i,0,int(sx)-1));
                float value=float((dst[old+t/4]>>((t%4)*8))&255u);
                int d=abs(i);
                row+=value*(d==0?0.3990502797f:d==1?0.2420362294f:d==2?0.0540055826f:0.0044330482f);
            }
            int d=abs(j);
            sum+=row*(d==0?0.3990502797f:d==1?0.2420362294f:d==2?0.0540055826f:0.0044330482f);
        }
        packed|=uint(sum+0.5f)<<(8*c);
    }
    dst[idx+pos]=packed;
}
FN void propagateFlow(uint pos,STUDIO_DST){
    if(pos>=dst[0])return;
    uint k=pos*4;
    if(TO_FLOAT(src[k+3])>0 && TO_FLOAT(src[k+2])<=1.5f){
        dst[20+2*pos]=src[k];dst[21+2*pos]=src[k+1];
    }
}
