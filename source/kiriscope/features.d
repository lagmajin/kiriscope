module kiriscope.features;

import kiriscope.mat : Mat8;
import kiriscope.vectorops : VectorFilters;
import kiriscope.cpu : CpuPipeline;
import std.algorithm : min,max,sort;
import std.math : atan2,cos,sin,round;
import std.exception : enforce;
import core.bitop : popcnt,bsf;

struct OrbPoint {
    double x,y,angle;
    int level,score;
    ulong[4] bits;
}
struct BinaryMatch {
    size_t query,train;
    int distance;
}

private enum dx=[0,1,2,3,3,3,2,1,0,-1,-2,-3,-3,-3,-2,-1];
private enum dy=[-3,-3,-2,-1,0,1,2,3,3,3,2,1,0,-1,-2,-3];

private int fast9(const Mat8 src,int x,int y,int threshold){
    return arc(src.row(y).ptr+x,src.stride,threshold);
}

private int arc(const(ubyte)* ptr,size_t pitch,int threshold){
    int center=*ptr;
    auto step=cast(ptrdiff_t)pitch;
    // A contiguous arc of 9 must cover at least two cardinal samples.
    int hi,lo;
    static foreach(i;[0,4,8,12]){{
        int d=ptr[step*dy[i]+dx[i]]-center;
        hi+=d>threshold;lo+=d< -threshold;
    }}
    if(hi<2 && lo<2)return 0;
    int[24] delta=void;
    uint bright,dark;
    static foreach(i;0..16){{
        int d=ptr[step*dy[i]+dx[i]]-center;
        delta[i]=d;
        bright|=uint(d>threshold)<<i;
        dark|=uint(d< -threshold)<<i;
    }}
    // Duplicate the circle and retain starts of runs of 2, 4, 8 and 9.
    static uint starts(uint mask){
        mask|=mask<<16;
        uint original=mask;
        mask&=mask>>1;
        mask&=mask>>2;
        mask&=mask>>4;
        return mask&(original>>8)&0xffff;
    }
    uint valid=starts(bright)|starts(dark);
    if(!valid)return 0;
    delta[16..24]=delta[0..8];
    int score;
    while(valid){
        int start=bsf(valid);
        valid&=valid-1;
        int strength=255;
        foreach(i;start..start+9){
            strength=min(strength,delta[i]<0?-delta[i]:delta[i]);
        }
        score=max(score,strength);
    }
    return score>threshold?score:0;
}

package struct Offset {int x,y;}
private Offset[512] samplePattern(){
    uint seed=173;
    Offset[512] points;
    foreach(ref p;points){
        do{
            seed=1664525*seed+1013904223;
            p.x=cast(int)((seed>>16)%31)-15;
            seed=1664525*seed+1013904223;
            p.y=cast(int)((seed>>16)%31)-15;
        }while(p.x*p.x+p.y*p.y>225);
    }
    return points;
}
package static immutable pattern=samplePattern();

private void describe(const Mat8 src,const Mat8 smooth,ref OrbPoint p){
    int x=cast(int)p.x,y=cast(int)p.y;
    int mx,my;
    foreach(j;-15..16){
        auto row=src.row(y+j);
        foreach(i;-15..16)if(i*i+j*j<=225){
            int v=row[x+i];
            mx+=i*v;my+=j*v;
        }
    }
    p.angle=atan2(double(my),double(mx));
    double a=cos(p.angle),b=sin(p.angle);
    int sample(Offset q){
        double fx=a*q.x-b*q.y,fy=b*q.x+a*q.y;
        int u=cast(int)(fx+(fx>=0?0.5:-0.5));
        int v=cast(int)(fy+(fy>=0?0.5:-0.5));
        return smooth.row(y+v)[x+u];
    }
    foreach(i;0..256)if(sample(pattern[2*i])<sample(pattern[2*i+1]))
        p.bits[i/64]|=1UL<<(i%64);
}

/// Oriented FAST and rotated BRIEF. Kiri-specific sampling pattern.
OrbPoint[] detectOrb(Mat8 src,int limit=500,int levels=4,int threshold=20){
    enforce(!src.empty && src.channels==1 && limit>0 && levels>0 && levels<=32 &&
            threshold>=0 && threshold<=255);
    auto cpu=new CpuPipeline(1);
    scope(exit)cpu.close();
    auto resizer=new VectorFilters();
    OrbPoint[] result;
    double factor=1;
    foreach(level;0..levels){
        int w=cast(int)round(src.width/factor),h=cast(int)round(src.height/factor);
        if(w<33 || h<33 || result.length>=limit)break;
        Mat8 image=src;
        if(level){image=Mat8.init;resizer.resizeInto(src,image,w,h);}
        auto scores=new ubyte[size_t(w)*h];
        foreach(y;16..h-16){
            auto row=image.row(y);
            foreach(x;16..w-16)
                scores[size_t(y)*w+x]=cast(ubyte)arc(row.ptr+x,image.stride,threshold);
        }
        size_t[256] histogram;
        size_t[] peaks;
        foreach(y;16..h-16)foreach(x;16..w-16){
            auto index=size_t(y)*w+x;
            int s=scores[index];
            if(!s)continue;
            bool peak=true;
            foreach(j;y-1..y+2)foreach(i;x-1..x+2){
                auto k=size_t(j)*w+i;
                if(scores[k]>s || (scores[k]==s && k<index))peak=false;
            }
            if(peak){peaks~=index;histogram[s]++;}
        }

        // Geometric allocation favors native-resolution corners.
        double sum=1,weight=1;
        foreach(i;level+1..levels){weight/=1.5;sum+=weight;}
        auto quota=cast(size_t)round((limit-result.length)/sum);
        auto candidates=new OrbPoint[min(quota,peaks.length)];
        size_t bucket;
        foreach_reverse(ref count;histogram){
            auto total=count;count=bucket;bucket+=total;
        }
        foreach(index;peaks){
            auto score=scores[index];
            auto i=histogram[score]++;
            if(i<candidates.length)candidates[i]=OrbPoint(index%w,index/w,0,level,score);
        }
        Mat8 smooth;
        cpu.gaussianInto(image,smooth,3,2);
        foreach(ref p;candidates[0..min(quota,$)]){
            describe(image,smooth,p);
            p.x=(p.x+0.5)*src.width/w-0.5;
            p.y=(p.y+0.5)*src.height/h-0.5;
            result~=p;
        }
        factor*=1.2;
    }
    return result;
}

/// Brute-force Hamming, optional mutual nearest neighbor check.
BinaryMatch[] matchOrb(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual=true,int maxDistance=256){
    enforce(maxDistance>=0 && maxDistance<=256);
    version(LDC)version(X86_64){
        import core.cpuid : hasPopcnt;
        if(hasPopcnt)return hardware(a,b,mutual,maxDistance);
    }
    return matchCore!false(a,b,mutual,maxDistance);
}
version(LDC)version(X86_64){
    import ldc.attributes : target;
    @target("popcnt")
    private BinaryMatch[] hardware(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual,int maxDistance){
        return matchCore!true(a,b,mutual,maxDistance);
    }
}
private BinaryMatch[] matchCore(bool specialized)(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual,int maxDistance){
    pragma(inline,true);
    BinaryMatch[] matches;
    if(!a.length || !b.length)return matches;
    auto back=new size_t[b.length];
    auto best=new int[b.length];best[]=257;
    foreach(i,ref p;a){
        int dist=257;
        size_t idx;
        foreach(j,ref q;b){
            int d;
            static foreach(k;0..4)d+=popcnt(p.bits[k]^q.bits[k]);
            if(d<dist){idx=j;dist=d;}
            if(mutual && d<best[j]){back[j]=i;best[j]=d;}
        }
        if(dist<=maxDistance)matches~=BinaryMatch(i,idx,dist);
    }
    if(mutual){
        size_t n;
        foreach(m;matches)if(back[m.train]==m.query)matches[n++]=m;
        matches.length=n;
    }
    return matches;
}

unittest {
    auto a=Mat8(99,81);
    a.pixels[]=17;
    assert(!detectOrb(a).length);
    uint seed=1;
    foreach(ref p;a.pixels){seed=1664525*seed+1013904223;p=cast(ubyte)(seed>>24);}
    auto pts=detectOrb(a,64);
    assert(pts.length>20);
    auto pairs=matchOrb(pts,pts);
    assert(pairs.length==pts.length);
    foreach(m;pairs)assert(m.distance==0 && m.query==m.train);
}

unittest {
    // Contiguous FAST arc wrapping at sample 15, both polarities.
    auto src=Mat8(9,9);
    foreach(value;[70,130]){
        src.pixels[]=100;
        foreach(i;12..21){
            int j=i%16;
            src.row(4+dy[j])[4+dx[j]]=cast(ubyte)value;
        }
        assert(fast9(src,4,4,20)==30);
        assert(fast9(src,4,4,30)==0);
        src.row(4+dy[0])[4+dx[0]]=100;
        assert(fast9(src,4,4,20)==0);
    }
    OrbPoint[] a=[OrbPoint.init,OrbPoint.init];
    a[1].bits[0]=3;
    assert(matchOrb(a,a[0..1],false,1).length==1);
    assert(matchOrb(a,a[0..1],false,2).length==2);
    assert(matchOrb(a,a[0..1],true).length==1);
}
