// Vision workspaces use 32-bit words. Two feature banks of 4096 points.
// [header|matches|points|nearest|256 x 256 histogram|four level planes]
static const uint POINTS=8208, NEAREST=106512, HIST=114704, PLANES=180240;
groupshared uint histogram[256];
groupshared float2 fftTile[2048];

float2 multiplyPhase(float2 z,float2 t){
    return float2(z.x*t.x-z.y*t.y,z.x*t.y+z.y*t.x);
}
// A 4-way store can scatter adjacent lanes over the low bank bits.
uint firstIndex(uint i,bool scatter){
    return scatter ? i ^ ((i>>4)&3) : i;
}
// UHD row and transposed column transforms have constant radix schedules.
void radixStage(uint row,uint lane,uint len,uint bank,uint span,uint r,bool inv,bool directStore){
    uint groupSize=r*span;
    if(r==4){
        for(uint k=lane;k<len/4;k+=256){
            uint j=k%span,idx=k/span*groupSize+j;
            float2 t;
            sincos((inv?1.57079632679:-1.57079632679)*float(j)/span,t.y,t.x);
            float2 u=multiplyPhase(t,t);
            bool scatter=span==4 && (level&0x02000000u) && (level&0x04000000u) && (level&0x10000000u) && !(level&1);
            float2 a=fftTile[bank+firstIndex(k,scatter)],b=multiplyPhase(fftTile[bank+firstIndex(k+len/4,scatter)],t);
            float2 c=multiplyPhase(fftTile[bank+firstIndex(k+len/2,scatter)],u);
            float2 d=multiplyPhase(fftTile[bank+firstIndex(k+3*(len/4),scatter)],multiplyPhase(t,u));
            float2 odd=b-d,rot=(inv?1.0:-1.0)*float2(-odd.y,odd.x);
            fftTile[1024-bank+idx]=(a+c)+(b+d);
            fftTile[1024-bank+idx+span]=(a-c)+rot;
            fftTile[1024-bank+idx+2*span]=(a+c)-(b+d);
            fftTile[1024-bank+idx+3*span]=(a-c)-rot;
        }
    }else if(r==5){
        for(uint k=lane;k<len/5;k+=256){
            uint j=k%span,idx=k/span*groupSize+j;
            float2 t;
            sincos((inv?1.25663706144:-1.25663706144)*float(j)/span,t.y,t.x);
            float2 u=multiplyPhase(t,t);
            float2 a=fftTile[bank+k],b=multiplyPhase(fftTile[bank+k+len/5],t);
            float2 c=multiplyPhase(fftTile[bank+k+2*(len/5)],u);
            float2 d=multiplyPhase(fftTile[bank+k+3*(len/5)],multiplyPhase(t,u));
            float2 e=multiplyPhase(fftTile[bank+k+4*(len/5)],multiplyPhase(u,u));
            float2 s=b+e,v=c+d;
            float2 m=a+.30901699437*s-.80901699437*v;
            float2 p=a-.80901699437*s+.30901699437*v;
            float2 g=.95105651630*(b-e)+.58778525229*(c-d);
            float2 z=.58778525229*(b-e)-.95105651630*(c-d);
            float2 rot=(inv?1.0:-1.0)*float2(-g.y,g.x);
            float2 rot2=(inv?1.0:-1.0)*float2(-z.y,z.x);
            if(directStore){
                uint outIndex=row*len+idx;
                float2 outputs[5]={a+s+v,m+rot,p+rot2,p-rot2,m-rot};
                [unroll]for(uint jOut=0;jOut<5;jOut++)
                    writeZ(outIndex+jOut*span,inv?outputs[jOut]/len:outputs[jOut]);
                continue;
            }
            fftTile[1024-bank+idx]=a+s+v;
            fftTile[1024-bank+idx+span]=m+rot;
            fftTile[1024-bank+idx+2*span]=p+rot2;
            fftTile[1024-bank+idx+3*span]=p-rot2;
            fftTile[1024-bank+idx+4*span]=m-rot;
        }
    }else if(r==3){
        for(uint k=lane;k<len/3;k+=256){
            uint j=k%span,idx=k/span*groupSize+j;
            float2 t;
            sincos((inv?2.09439510239:-2.09439510239)*float(j)/span,t.y,t.x);
            float2 a=fftTile[bank+k],b=multiplyPhase(fftTile[bank+k+len/3],t);
            float2 c=multiplyPhase(fftTile[bank+k+2*(len/3)],multiplyPhase(t,t));
            float2 mid=a-.5*(b+c),odd=b-c;
            float2 rot=(inv?.86602540378:-.86602540378)*float2(-odd.y,odd.x);
            fftTile[1024-bank+idx]=a+b+c;
            fftTile[1024-bank+idx+span]=mid+rot;
            fftTile[1024-bank+idx+2*span]=mid-rot;
        }
    }
}
void tiledSpectrum(uint row,uint lane){
    bool column=(level&1)!=0,inv=(level&2)!=0;
    uint parts=1+((level>>2)&65535),part=row%parts;
    row/=parts;
    uint len=(column?h:w)/parts;
    uint span=1,bank=0;
    // The first radix-four stage has unit twiddles. Store its outputs directly.
    if(!column && len%4==0 && (level&0x10000000u) && (level&0x80000000u)){
        span=4;
        if(lane<len/4){
            uint start=row*w+lane*parts+part,stepSize=len/4*parts;
            float2 a=readZ(start),b=readZ(start+stepSize);
            float2 c=readZ(start+2*stepSize),d=readZ(start+3*stepSize);
            float2 odd=b-d,rot=(inv?1.0:-1.0)*float2(-odd.y,odd.x);
            bool scatter=(level&0x02000000u) && (level&0x04000000u);
            fftTile[firstIndex(4*lane,scatter)]=(a+c)+(b+d);
            fftTile[firstIndex(4*lane+1,scatter)]=(a-c)+rot;
            fftTile[firstIndex(4*lane+2,scatter)]=(a+c)-(b+d);
            fftTile[firstIndex(4*lane+3,scatter)]=(a-c)-rot;
        }
    }else for(uint k=lane;k<len;k+=256)fftTile[k]=readZ(column?(k*parts+part)*w+row:row*w+k*parts+part);
    GroupMemoryBarrierWithGroupSync();
    if(span==4 && !column && (level&0x04000000u) && (len==960 || len==720)){
        uint rowSlot=row*parts+part;
        if(len==960){
            radixStage(rowSlot,lane,960,0,4,4,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,960,1024,16,4,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,960,0,64,3,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,960,1024,192,5,inv,true);
        }else{
            radixStage(rowSlot,lane,720,0,4,4,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,720,1024,16,3,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,720,0,48,3,inv,false);
            GroupMemoryBarrierWithGroupSync();
            radixStage(rowSlot,lane,720,1024,144,5,inv,true);
        }
        return;
    }
    [loop]while(span<len){
        uint rem=len/span;
        uint r=rem%2==0?2:(rem%3==0?3:(rem%5==0?5:7));
        if(rem%4==0 && (level&0x80000000u))r=4;
        uint groupSize=r*span;
        // The last stage reads the completed bank and owns its output indices.
        if(groupSize==len && !column && (level&0x08000000u) && r==5 && !(level&0x20000000u)){
            for(uint k=lane;k<len;k+=256){
                uint base=k%span;
                float2 v=fftTile[bank+base];
                [unroll]for(uint q=1;q<5;q++){
                    float theta=(inv?6.28318530718:-6.28318530718)*float((q*k)%len)/len;
                    v+=rotatePhase(fftTile[bank+base+q*span],theta);
                }
                writeZ(row*w+part*len+k,inv?v/len:v);
            }
            return;
        }
        if(r==4 || (r==5 && (level&0x20000000u)) || (r==3 && (level&0x40000000u))){
            radixStage(row*parts+part,lane,len,bank,span,r,inv,
                       groupSize==len && !column && (level&0x08000000u));
        }else if(r==2 && (level&0x80000000u)){
            // Both outputs share the same rotated second input.
            for(uint k=lane;k<len/2;k+=256){
                uint j=k%span,idx=k/span*groupSize+j;
                float2 a=fftTile[bank+k],b=fftTile[bank+k+len/2];
                if(j)b=rotatePhase(b,(inv?3.14159265359:-3.14159265359)*float(j)/span);
                fftTile[1024-bank+idx]=a+b;
                fftTile[1024-bank+idx+span]=a-b;
            }
        }else for(uint k=lane;k<len;k+=256){
            uint j=k%groupSize,base=k/groupSize*span+j%span;
            float2 v=fftTile[bank+base];
            [loop]for(uint q=1;q<r;q++){
                float theta=(inv?6.28318530718:-6.28318530718)*float((q*j)%groupSize)/groupSize;
                v+=rotatePhase(fftTile[bank+base+q*(len/r)],theta);
            }
            fftTile[1024-bank+k]=v;
        }
        if(groupSize==len && r==5 && !column && (level&0x08000000u))return;
        GroupMemoryBarrierWithGroupSync();
        bank=1024-bank;span=groupSize;
    }
    for(uint i=lane;i<len;i+=256)
        writeZ(column?(part*len+i)*w+row:row*w+part*len+i,inv?fftTile[bank+i]/len:fftTile[bank+i]);
}
uint fetchGray(uint x,uint y){
    uint idx=y*src[0]+x;
    return (src[1026+idx/4]>>((idx%4)*8))&255;
}
uint orbResample(uint2 loc){
    if(w==src[0] && h==src[1])return fetchGray(loc.x,loc.y);
    if(w*h<=4194304){
        uint2 denom=2*uint2(w,h);
        uint2 num=(2*loc+1)*uint2(src[0],src[1])-uint2(w,h);
        uint2 low=num/denom,high=min(low+1,uint2(src[0]-1,src[1]-1)),f=num%denom;
        uint top=fetchGray(low.x,low.y)*(denom.x-f.x)+fetchGray(high.x,low.y)*f.x;
        uint bot=fetchGray(low.x,high.y)*(denom.x-f.x)+fetchGray(high.x,high.y)*f.x;
        return (top*(denom.y-f.y)+bot*f.y+2*w*h)/(4*w*h);
    }
    float2 p=(float2(loc)+0.5)*float2(src[0],src[1])/float2(w,h)-0.5;
    uint2 l=uint2(max(p,0)),u=min(l+1,uint2(src[0]-1,src[1]-1));
    float2 t=frac(max(p,0));
    float a=lerp(float(fetchGray(l.x,l.y)),float(fetchGray(u.x,l.y)),t.x);
    float b=lerp(float(fetchGray(l.x,u.y)),float(fetchGray(u.x,u.y)),t.x);
    return uint(lerp(a,b,t.y)+0.5);
}
uint residentCorner(uint i,uint threshold){
    if(i%w<16||i%w>=w-16||i/w<16||i/w>=h-16)return 0;
    int center=int(dst[PLANES+i]),diff[16];uint hi=0,lo=0;
    [unroll]for(uint t=0;t<16;t++){
        int d=int(dst[PLANES+i+orbDX(t)+orbDX((t+12)&15)*int(w)])-center;
        diff[t]=abs(d);
        hi|=uint(d>int(threshold))<<t;lo|=uint(d< -int(threshold))<<t;
    }
    uint best=0;
    for(uint mask=orbRuns(hi)|orbRuns(lo);mask;mask&=mask-1){
        uint score=255,start=firstbitlow(mask);
        [unroll]for(uint j=0;j<9;j++)score=min(score,uint(diff[(start+j)&15]));
        best=max(best,score);
    }
    return best;
}
uint reflectOrb(int x,int len){return uint(x<0?-x:(x>=len?2*len-2-x:x));}
static const float weightsOrb[4]={0.216105941,0.190712824,0.131074879,0.070159327};

uint rotatedSample(uint pos,uint t,float a,float b){
    float2 q=float2(asint(src[2+2*t]),asint(src[3+2*t]));
    float2 d=float2(a*q.x-b*q.y,b*q.x+a*q.y);
    int2 delta=int2(sign(d)*floor(abs(d)+0.5));
    return dst[PLANES+(sobel==46?3:1)*w*h+pos+delta.x+delta.y*int(w)];
}

void residentFeatures(uint2 loc,uint groupX,uint lane){
    uint n=w*h,i=loc.y*w+loc.x,slot=level&1;
    uint cap=((level>>1)&4095)+1,octave=(level>>21)&31,levels=1+((level>>26)&31);
    uint bank=POINTS+slot*4096*12;
    if(sobel==43){
        // Load a 16x16 output tile plus the three-pixel Gaussian halo.
        uint2 origin=loc/16*16;
        for(uint j=lane;j<484;j+=256){
            uint x=reflectOrb(int(origin.x+j%22)-3,int(w));
            uint y=reflectOrb(int(origin.y+j/22)-3,int(h));
            fftTile[j].x=float(orbResample(uint2(x,y)));
        }
        GroupMemoryBarrierWithGroupSync();
        for(uint k=lane;k<352;k+=256){
            float sum=0;
            [unroll]for(int t=-3;t<=3;t++)
                sum+=weightsOrb[abs(t)]*fftTile[k/16*22+k%16+3+t].x;
            fftTile[484+k].x=sum;
        }
        GroupMemoryBarrierWithGroupSync();
        if(loc.x>=w||loc.y>=h)return;
        if(i==0&&octave==0)dst[slot]=0;
        dst[PLANES+i]=uint(fftTile[(lane/16+3)*22+lane%16+3].x);
        float sum=0;
        [unroll]for(int t=-3;t<=3;t++)
            sum+=weightsOrb[abs(t)]*fftTile[484+lane+(t+3)*16].x;
        dst[PLANES+3*n+i]=uint(sum+0.5);
    }else if(sobel<32 || sobel==44){
        if(loc.x>=w||loc.y>=h)return;
        if(sobel==29){
            if(i==0&&octave==0)dst[slot]=0;
            dst[PLANES+i]=orbResample(loc);
        }else if(sobel==30){
            dst[PLANES+n+i]=residentCorner(i,(level>>13)&255);
        }else{
            uint s=dst[PLANES+n+i];
            if(s){
                [unroll]for(int j=-1;j<=1;j++)[unroll]for(int k=-1;k<=1;k++){
                    uint other=i+j*int(w)+k,score=dst[PLANES+n+other];
                    if(score>s||(score==s&&other<i))s=0;
                }
            }
            dst[PLANES+2*n+i]=s;
            if(sobel==44)return;
            float sum=0;
            [unroll]for(int t=-3;t<=3;t++)
                sum+=weightsOrb[abs(t)]*dst[PLANES+loc.y*w+reflectOrb(int(loc.x)+t,int(w))];
            dst[PLANES+3*n+i]=asuint(sum);
        }
    }else if(sobel==32 || sobel==45){
        // Contiguous stripes preserve the row-major tie break within each score.
        histogram[lane]=0;
        GroupMemoryBarrierWithGroupSync();
        uint stripe=(n+255)/256;
        for(uint j=lane;j<stripe;j+=256){
            uint idx=groupX*stripe+j;
            if(idx<n){
                uint s=dst[PLANES+2*n+idx];
                if(s)InterlockedAdd(histogram[s],1);
                if(sobel==45)continue;
                float sum=0;
                [unroll]for(int t=-3;t<=3;t++)
                    sum+=weightsOrb[abs(t)]*asfloat(dst[PLANES+3*n+reflectOrb(int(idx/w)+t,int(h))*w+idx%w]);
                dst[PLANES+n+idx]=uint(sum+0.5);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        dst[HIST+groupX*256+lane]=histogram[lane];
    }else if(sobel==33){
        uint count=0;
        [loop]for(uint block=0;block<256;block++)count+=dst[HIST+block*256+lane];
        histogram[lane]=count;
        GroupMemoryBarrierWithGroupSync();
        uint start=0;
        [loop]for(uint s=lane+1;s<256;s++)start+=histogram[s];
        if(lane==0){
            float sum=1,t=1;
            for(uint l=octave+1;l<levels;l++){t/=1.5;sum+=t;}
            uint base=dst[slot],take=min(start,uint((cap-base)/sum+0.5));
            dst[3]=base;dst[4]=take;dst[slot]=base+take;
        }
        [loop]for(uint b=0;b<256;b++){
            uint addr=HIST+b*256+lane,v=dst[addr];
            dst[addr]=start;start+=v;
        }
    }else if(sobel==34 && !(level&0x80000000u)){
        // One group per stripe. Use the rank of equal scores in raster order.
        uint stripe=(n+255)/256;
        histogram[lane]=dst[HIST+groupX*256+lane];
        GroupMemoryBarrierWithGroupSync();
        for(uint offset=0;offset<stripe;offset+=256){
            uint j=groupX*stripe+offset+lane;
            uint s=0;
            if(offset+lane<stripe && j<n)s=dst[PLANES+2*n+j];
            fftTile[lane].x=float(s);
            GroupMemoryBarrierWithGroupSync();
            uint first=histogram[s];
            if(s && first<dst[4]){
                uint rank=first;
                [loop]for(uint r=0;r<lane;r++)rank+=uint(fftTile[r].x==float(s));
                if(rank<dst[4]){
                    uint base=bank+12*(dst[3]+rank);
                    dst[base]=j;dst[base+3]=(octave<<8)|s;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            if(s)InterlockedAdd(histogram[s],1);
            GroupMemoryBarrierWithGroupSync();
        }
    }else if(sobel==34){
        uint stripe=(n+255)/256;
        [loop]for(uint j=lane*stripe;j<min(n,(lane+1)*stripe);j++){
            uint s=dst[PLANES+2*n+j];
            if(s){
                uint addr=HIST+lane*256+s,rank=dst[addr];dst[addr]=rank+1;
                if(rank<dst[4]){
                    uint base=bank+12*(dst[3]+rank);
                    dst[base]=j;dst[base+3]=(octave<<8)|s;
                }
            }
        }
    }else if(sobel==42 || sobel==46){
        // One point per workgroup, one binary test per lane.
        if(groupX>=min(cap,dst[4]) || dst[3]+groupX>=cap)return;
        uint base=bank+12*(dst[3]+groupX);
        if(!lane)histogram[0]=dst[base];
        GroupMemoryBarrierWithGroupSync();
        uint pos=histogram[0];
        GroupMemoryBarrierWithGroupSync();
        if(pos>=n||pos%w<16||pos/w<16||pos%w>=w-16||pos/w>=h-16)return;
        int2 m=0;
        for(uint j=lane;j<961;j+=256){
            int x=int(j%31)-15,y=int(j/31)-15;
            if(x*x+y*y<=225)m+=int2(x,y)*int(dst[PLANES+pos+y*int(w)+x]);
        }
        fftTile[lane]=float2(m);
        GroupMemoryBarrierWithGroupSync();
        [unroll]for(uint step=128;step;step>>=1){
            if(lane<step)fftTile[lane]+=fftTile[lane+step];
            GroupMemoryBarrierWithGroupSync();
        }
        if(!lane){
            float2 v=fftTile[0];
            float angle=any(v!=0)?atan2(v.y,v.x):0;
            float a,b;sincos(angle,b,a);
            fftTile[0]=float2(a,b);
            dst[base]=asuint((pos%w+0.5)*src[0]/w-0.5);
            dst[base+1]=asuint((pos/w+0.5)*src[1]/h-0.5);
            dst[base+2]=asuint(angle);
        }
        GroupMemoryBarrierWithGroupSync();
        float2 cs=fftTile[0];
        histogram[lane]=uint(rotatedSample(pos,2*lane,cs.x,cs.y)<rotatedSample(pos,2*lane+1,cs.x,cs.y))<<(lane%32);
        GroupMemoryBarrierWithGroupSync();
        if(lane<8){
            uint word=0;
            [unroll]for(uint b=0;b<32;b++)word|=histogram[32*lane+b];
            dst[base+4+lane]=word;
        }
    }else if(sobel==35){
        uint index=groupX*256+lane;
        if(index>=min(cap,dst[4])||dst[3]+index>=cap)return;
        uint base=bank+12*(dst[3]+index),pos=dst[base];
        if(pos>=n||pos%w<16||pos/w<16||pos%w>=w-16||pos/w>=h-16)return;
        int mx=0,my=0;
        [loop]for(int y=-15;y<=15;y++)[loop]for(int x=-15;x<=15;x++)if(x*x+y*y<=225){
            int value=int(dst[PLANES+pos+y*int(w)+x]);mx+=x*value;my+=y*value;
        }
        float angle=(mx||my)?atan2(float(my),float(mx)):0;
        float a,b;sincos(angle,b,a);
        dst[base]=asuint((pos%w+0.5)*src[0]/w-0.5);
        dst[base+1]=asuint((pos/w+0.5)*src[1]/h-0.5);
        dst[base+2]=asuint(angle);
        [loop]for(uint k=0;k<8;k++){
            uint word=0;
            [loop]for(uint bit=0;bit<32;bit++){
                uint t=k*64+2*bit;
                word|=uint(rotatedSample(pos,t,a,b)<rotatedSample(pos,t+1,a,b))<<bit;
            }
            dst[base+4+k]=word;
        }
    }else if(sobel==36){
        // Each workgroup reads one immutable descriptor and reduces its best match.
        uint from=groupX/4096,idx=groupX%4096;
        if(idx>=min(src[from],4096u))return;
        uint best=0xffffffff,len=min(src[1-from],4096u);
        [loop]for(uint j=lane;j<len;j+=256){
            uint dist=0;
            [unroll]for(uint k=0;k<8;k++)dist+=countbits(
                src[POINTS+12*groupX+4+k]^src[POINTS+12*((1-from)*4096+j)+4+k]);
            best=min(best,(dist<<16)|j);
        }
        histogram[lane]=best;
        GroupMemoryBarrierWithGroupSync();
        [unroll]for(uint step=128;step>0;step>>=1){
            if(lane<step)histogram[lane]=min(histogram[lane],histogram[lane+step]);
            GroupMemoryBarrierWithGroupSync();
        }
        if(!lane)dst[8208+groupX]=histogram[0];
    }else if(sobel==37){
        uint n0=min(src[0],4096u),n1=min(src[1],4096u);
        uint low=lane*16,high=min(low+16,n0);
        uint mask=0;
        [loop]for(uint j=low;j<high;j++){
            uint word=dst[8208+j],other=word&65535;
            if((word>>16)<=level && other<n1 && (dst[8208+4096+min(other,4095u)]&65535)==j)
                mask|=1u<<(j-low);
        }
        histogram[lane]=countbits(mask);
        GroupMemoryBarrierWithGroupSync();
        uint start=0;
        [loop]for(uint k=0;k<lane;k++)start+=histogram[k];
        if(lane==255)dst[2]=start+histogram[255];
        [loop]for(uint bit=0;bit<16;bit++)if(mask&(1u<<bit)){
            dst[16+2*start]=low+bit;dst[17+2*start]=dst[8208+low+bit];start++;
        }
    }
}
