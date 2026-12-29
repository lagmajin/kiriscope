module kiriscope.portable;
import kiriscope.compute : Context,Backend;
import kiriscope.spectral : SpectrumValue;
import kiriscope.mat : Mat64f,Mat8;
import kiriscope.features : OrbPoint,BinaryMatch,pattern;
import kiriscope.vectorops : VectorFilters;
import kiriscope.cpu : CpuPipeline;
import std.algorithm : min;
import std.math : round;
import std.exception : enforce;

/// Single-precision compute through Vulkan or DirectX 12.
final class PortableVision {
    private alias Step=Context.VisionStep;
    private Context ctx;
    this(Backend backend,string path){
        enforce(backend==Backend.vulkan || backend==Backend.directX12);
        ctx=Context.open(backend,path);
    }
    void close(){ctx.close();}

    private void transform(uint[] data,int w,int h,bool cosine,bool inverse){
        enforce(w>0 && h>0 && w<=16384 && h<=16384 && long(w)*h<=(1<<24));
        Step[] steps;
        if(cosine)steps~=Step(23,w,h,inverse);
        foreach(axis;0..2){
            int n=axis?h:w;
            for(int span=1;span<n;){
                int remaining=n/span,r=2;
                while(r<remaining && remaining%r)r++;
                steps~=Step(22,w,h,cast(uint)((span<<18)|(r<<2)|(inverse?2:0)|axis));
                span*=r;
            }
        }
        if(cosine)steps~=Step(24,w,h,inverse);
        ctx.visionRun(data,data,steps);
    }
    void fft2InPlace(SpectrumValue[] samples,int w,int h,bool inverse=false){
        enforce(w>0 && h>0 && long(w)*h==samples.length && samples.length<=(1<<24));
        auto data=new float[2*samples.length];
        foreach(i,x;samples){data[i*2]=cast(float)x.re;data[i*2+1]=cast(float)x.im;}
        transform(cast(uint[])data,w,h,false,inverse);
        foreach(i,ref x;samples)x=SpectrumValue(data[2*i],data[2*i+1]);
    }
    Mat64f dct2(const Mat64f src,bool inverse=false){
        enforce(!src.empty && src.channels==1 && long(src.width)*src.height<=(1<<24));
        auto dst=src.clone();
        auto data=new float[dst.pixels.length*2];
        foreach(i,x;dst.pixels){data[2*i]=cast(float)x;data[2*i+1]=0;}
        transform(cast(uint[])data,src.width,src.height,true,inverse);
        foreach(i,ref x;dst.pixels)x=data[2*i];
        return dst;
    }

    /// FAST, NMS and rotated BRIEF on GPU. Pyramid and ranking on CPU.
    OrbPoint[] detectOrb(Mat8 src,int limit=500,int levels=4,int threshold=20){
        enforce(!src.empty && src.channels==1 && limit>0 && limit<=65535 &&
                levels>0 && levels<=32 && threshold>=0 && threshold<=255 &&
                src.width<=16384 && src.height<=16384 && long(src.width)*src.height<=(1<<23));
        auto cpu=new CpuPipeline(1);
        scope(exit)cpu.close();
        auto resize=new VectorFilters;
        double factor=1;
        OrbPoint[] result;
        foreach(l;0..levels){
            int w=cast(int)round(src.width/factor),h=cast(int)round(src.height/factor);
            if(w<33 || h<33 || result.length>=limit)break;
            Mat8 image,smooth;
            if(l)resize.resizeInto(src,image,w,h);else image=src;
            factor*=1.2;
            int n=w*h;
            auto buffer=new uint[2*n+1024+limit];
            foreach(y;0..h)foreach(x,p;image.row(y))buffer[y*w+x]=p;
            auto scores=new uint[n];
            ctx.visionRun(buffer[0..n],scores,[Step(25,w,h,threshold),Step(26,w,h,0)]);
            size_t[256] offsets;
            foreach(score;scores)if(score)offsets[score]++;
            size_t count;
            foreach_reverse(ref x;offsets){auto old=x;x=count;count+=old;}
            double sum=1,t=1;
            foreach(i;l+1..levels){t/=1.5;sum+=t;}
            count=min(count,cast(size_t)round((limit-result.length)/sum));
            if(!count)continue;
            foreach(i,s;scores)if(s){
                auto rank=offsets[s]++;
                if(rank<count)buffer[2*n+1024+rank]=cast(uint)i;
            }
            cpu.gaussianInto(image,smooth,3,2);
            foreach(i,x;smooth.pixels)buffer[n+i]=x;
            foreach(i,p;pattern){
                buffer[2*n+2*i]=cast(uint)p.x;
                buffer[2*n+2*i+1]=cast(uint)p.y;
            }
            auto desc=new uint[9*count];
            ctx.visionRun(buffer[0..2*n+1024+count],desc,[Step(27,w,h,cast(uint)count)]);
            foreach(i;0..count){
                uint j=buffer[2*n+1024+i];
                union Angle {uint u;float f;}
                Angle angle;angle.u=desc[9*i];
                OrbPoint p=OrbPoint((j%w+0.5)*src.width/w-0.5,(j/w+0.5)*src.height/h-0.5,
                                    angle.f,l,scores[j]);
                foreach(k;0..4)p.bits[k]=desc[9*i+1+2*k]|(ulong(desc[9*i+2+2*k])<<32);
                result~=p;
            }
        }
        return result;
    }

    BinaryMatch[] matchOrb(const(OrbPoint)[] a,const(OrbPoint)[] b,bool mutual=true,int maxDistance=256){
        enforce(a.length<=65535 && b.length<=65535 && maxDistance>=0 && maxDistance<=256);
        if(!a.length || !b.length)return null;
        auto data=new uint[8*(a.length+b.length)];
        size_t cursor;
        foreach(points;[a,b])foreach(ref p;points)foreach(word;p.bits){
            data[cursor++]=cast(uint)word;data[cursor++]=cast(uint)(word>>32);
        }
        auto indices=new uint[a.length+b.length];
        ctx.visionRun(data,indices,[Step(28,cast(uint)indices.length,1,cast(uint)a.length)]);
        BinaryMatch[] pairs;
        foreach(i,v;indices[0..a.length]){
            uint j=v&65535;
            if((v>>16)<=maxDistance && (!mutual || (indices[a.length+j]&65535)==i))
                pairs~=BinaryMatch(i,j,cast(int)(v>>16));
        }
        return pairs;
    }
}
