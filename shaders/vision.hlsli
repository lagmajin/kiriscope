// Two 32-bit words per complex number. Stockham pass, one output per invocation.
float2 readZ(uint i){return asfloat(uint2(src[2*i],src[2*i+1]));}
void writeZ(uint i,float2 z){dst[2*i]=asuint(z.x);dst[2*i+1]=asuint(z.y);}
float2 rotatePhase(float2 z,float theta){
    float c,s;sincos(theta,s,c);
    return float2(c*z.x-s*z.y,c*z.y+s*z.x);
}
uint reorder(uint j,uint n){return (j&1)?n-1-j/2:j/2;}
float dctScale(uint k,uint n){return sqrt((k==0?1.0:2.0)/n);}

int orbDX(uint t){
    static const int dx16[16]={0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1};
    return dx16[t];
}
uint orbRuns(uint bits){
    bits|=bits<<16;uint original=bits;
    bits&=bits>>1;bits&=bits>>2;bits&=bits>>4;
    return bits&(original>>8)&65535;
}
uint orbScore(uint i){
    if(i%w<16||i%w>=w-16||i/w<16||i/w>=h-16)return 0;
    int center=int(src[i]),diff[16];uint hi=0,lo=0;
    [unroll]for(uint t=0;t<16;t++){
        int d=int(src[i+orbDX(t)+orbDX((t+12)&15)*int(w)])-center;
        diff[t]=abs(d);
        hi|=uint(d>int(level))<<t;lo|=uint(d< -int(level))<<t;
    }
    uint best=0;
    for(uint mask=orbRuns(hi)|orbRuns(lo);mask;mask&=mask-1){
        uint score=255,start=firstbitlow(mask);
        [unroll]for(uint j=0;j<9;j++)score=min(score,uint(diff[(start+j)&15]));
        best=max(best,score);
    }
    return best;
}
uint orbPixel(uint pos,uint t,float a,float b){
    uint base=2*w*h+2*t;
    float2 q=float2(asint(src[base]),asint(src[base+1]));
    float2 uv=float2(a*q.x-b*q.y,b*q.x+a*q.y);
    int2 d=int2(sign(uv)*floor(abs(uv)+0.5));
    return src[w*h+pos+d.x+d.y*int(w)];
}
void visionPixel(uint2 loc){
    if(loc.x>=w||loc.y>=h)return;
    uint i=loc.y*w+loc.x,n=w*h;
    if(sobel==22){
        bool column=(level&1)!=0,inverse=(level&2)!=0;
        uint r=(level>>2)&65535,span=level>>18;
        uint len=column?h:w,k=column?loc.y:loc.x,groupSize=span*r;
        uint j=k%groupSize,base=k/groupSize*span+j%span;
        float2 result=0;
        [loop]for(uint q=0;q<r;q++){
            uint id=base+q*(len/r);
            float theta=(inverse?6.28318530718:-6.28318530718)*float((q*j)%groupSize)/groupSize;
            result+=rotatePhase(readZ(column?id*w+loc.x:loc.y*w+id),theta);
        }
        writeZ(i,inverse?result/r:result);
    }else if(sobel==23 || sobel==24){
        uint x=loc.x,y=loc.y;
        uint index=reorder(y,h)*w+reorder(x,w);
        float a=1.57079632679*x/w,b=1.57079632679*y/h;
        float f=dctScale(x,w)*dctScale(y,h);
        if(sobel==23){
            if(!level)writeZ(index,readZ(i));
            else{
                float v=readZ(i).x,u=x?readZ(y*w+w-x).x:0;
                float t=y?readZ((h-y)*w+x).x:0;
                float d=(x&&y)?readZ((h-y)*w+w-x).x:0;
                writeZ(i,rotatePhase(float2(v-d,-u-t)/f,a+b));
            }
        }else{
            float value=level?readZ(index).x:0.5*f*(rotatePhase(readZ(i),-a-b).x+
                rotatePhase(readZ(y*w+(x?w-x:0)),a-b).x);
            writeZ(i,float2(value,0));
        }
    }else if(sobel==25)dst[i]=orbScore(i);
    else if(sobel==26){
        uint s=src[i];
        if(s){
            [unroll]for(int j=-1;j<=1;j++)[unroll]for(int k=-1;k<=1;k++){
                uint other=i+j*int(w)+k;
                if(src[other]>s||(src[other]==s&&other<i))s=0;
            }
        }
        dst[i]=s;
    }else if(sobel==27 && i<level){
        uint pos=src[2*n+1024+i];
        int mx=0,my=0;
        [loop]for(int row=-15;row<=15;row++)[loop]for(int col=-15;col<=15;col++)
            if(col*col+row*row<=225){
                int v=int(src[pos+row*int(w)+col]);
                mx+=col*v;my+=row*v;
            }
        float angle=(mx||my)?atan2(float(my),float(mx)):0;
        float a,b;sincos(angle,b,a);
        dst[9*i]=asuint(angle);
        [loop]for(uint block=0;block<8;block++){
            uint word=0;
            [loop]for(uint j=0;j<32;j++){
                uint t=block*64+j*2;
                word|=uint(orbPixel(pos,t,a,b)<orbPixel(pos,t+1,a,b))<<j;
            }
            dst[9*i+1+block]=word;
        }
    }else if(sobel==28){
        uint count=w-level,first=i<level?level:0,last=i<level?w:level;
        uint best=0xffffffff;
        [loop]for(uint j=first;j<last;j++){
            uint distance=0;
            [unroll]for(uint b=0;b<8;b++)distance+=countbits(src[i*8+b]^src[j*8+b]);
            best=min(best,(distance<<16)|(j-first));
        }
        dst[i]=best;
    }
}
