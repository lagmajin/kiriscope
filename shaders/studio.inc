// Shared CUDA/HLSL. Source layout is owned by Context.studioDispatch.
FN float studioUnit(float v){return min(1.0f,max(0.0f,v));}
FN int studioGray(uint pos){return int((src[2u+pos/4u]>>((pos%4u)*8u))&255u);}
FN void studioPixel(uint pos, STUDIO_DST){
    uint count=src[0];
    if(pos>=count)return;
    if(sobel==5){
        uint stride=src[1],px=pos%stride,py=pos/stride;
        if(px<2||py<2||px+2>=stride||py+2>=count/stride){dst[pos]=0;return;}
        int xx=0,xy=0,yy=0;
        for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
            uint k=pos+j*stride+i;
            int u=studioGray(k+1)-studioGray(k-1);
            int v=studioGray(k+stride)-studioGray(k-stride);
            xx+=u*u;xy+=u*v;yy+=v*v;
        }
        float d=float(xx-yy);
        dst[pos]=TO_UINT(float(xx+yy)-sqrt(float(d*d+4.0f*xy*xy)));
        return;
    }
    uint k=8+4*pos,t=k+count*4;
    float a=studioUnit(TO_FLOAT(src[k+3])),s=TO_FLOAT(src[6]);
    float alpha=s+a*(1-s);
    for(uint c=0;c<3;c++){
        float b=TO_FLOAT(src[k+c]);
        float f=studioUnit(TO_FLOAT(src[t+c])*TO_FLOAT(src[1+c])*
                          (1.0f+(c==1?0.5f:-0.5f)*TO_FLOAT(src[4]))*TO_FLOAT(src[5]));
        float mixValue=src[7]==3?b*f:(src[7]==4?1-(1-b)*(1-f):f);
        float p=b*a*(1-s)+(studioUnit(mixValue)*a+f*(1-a))*s;
        dst[pos*4+c]=s==0?src[k+c]:TO_UINT(alpha<=1e-6f?0.0f:studioUnit(p/alpha));
    }
    dst[pos*4+3]=s==0?src[k+3]:TO_UINT(alpha<=1e-6f?0.0f:alpha);
}
