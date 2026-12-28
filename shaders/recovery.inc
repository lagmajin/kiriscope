// A thread tests all scale/angle variants of one reference/target pair.
FN void recovery(uint pos,STUDIO_DST){
    if(pos>=src[0])return;
    if(sobel==15){
        uint n=src[1],i=pos/n,j=pos%n;
        float best=-1;
        for(uint t=0;t<15;t++){
            float d=0;
            for(uint k=0;k<49;k++)
                d+=TO_FLOAT(src[4+((i*15+t)*49+k)])*TO_FLOAT(src[4+src[2]+k*n+j]);
            best=max(best,d);
        }
        dst[pos]=TO_UINT(best);
        return;
    }
    float x=2.0f*(pos%src[1]),y=2.0f*(pos/src[1]);
    float dotValue=0,sum=0,sq=0;
    for(uint k=0;k<64;k++){
        float px=x+TO_FLOAT(src[4+3*k]),py=y+TO_FLOAT(src[5+3*k]);
        if(px<0||py<0||px>=float(src[2]-1)||py>=float(src[3]-1)){
            dst[pos]=TO_UINT(-1.0f);return;
        }
        float v=lkSample(196,src[2],px,py);
        dotValue+=v*TO_FLOAT(src[6+3*k]);
        sum+=v;sq+=v*v;
    }
    float variance=sq-sum*sum/64;
    dst[pos]=TO_UINT(variance<64?-1.0f:dotValue/sqrt(variance));
}
