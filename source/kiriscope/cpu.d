module kiriscope.cpu;

import kiriscope.mat : Mat8;
import kiriscope.imgproc : Border, borderIndex, gaussianKernel;
import std.parallelism : TaskPool, totalCPUs;
import std.range : iota;
import std.algorithm : min, max;
import std.exception : enforce;

version(LDC) version(X86_64) version=KiriX64;

version(KiriX64){
    import core.cpuid : avx2;
    import core.simd : double4;
    import ldc.attributes : target;
    import ldc.simd : loadUnaligned, storeUnaligned;

    // Keep the portable caller free of AVX vector arguments.
    @target("avx2")
    private void vectorSum(double* dst, const(double*)[] rows, const(double)[] weights, int n){
        int i;
        for(;i<=n-8;i+=8){
            double4 a=0,b=0;
            foreach(k,p;rows){
                double4 w=weights[k];
                a+=loadUnaligned!double4(p+i)*w;
                b+=loadUnaligned!double4(p+i+4)*w;
            }
            storeUnaligned!double4(a,dst+i);
            storeUnaligned!double4(b,dst+i+4);
        }
        scalarSum(dst,rows,weights,n,i);
    }
}

private void scalarSum(double* dst,const(double*)[] rows,const(double)[] weights,int n,int first=0){
    foreach(i;first..n){
        double sum=0;
        foreach(k,p;rows)sum+=weights[k]*p[i];
        dst[i]=sum;
    }
}

private struct Band {
    double[] buffer;
    double*[] offsets;
    void reserve(size_t count,int taps){
        if(buffer.length<count)buffer.length=count;
        if(offsets.length<taps)offsets.length=taps;
    }
}

/// Reusable synchronous executor. Owns its pool. One caller at a time.
/// Close after the final frame. Width, channels and kernel may change between calls.
final class CpuPipeline {
    private TaskPool pool;
    private Band[] bands;
    private Mat8 snapshot;
    private double[] kernel;
    private double lastSigma;
    private bool closed, vectorized;
    private int active;

    this(uint threads=0,bool allowSIMD=true){
        auto count=threads?threads:min(8u,cast(uint)totalCPUs);
        enforce(count>0 && count<=256,"Expected 1..256 threads");
        bands=new Band[count];
        if(count>1)pool=new TaskPool(count-1);
        version(KiriX64)vectorized=allowSIMD && avx2;
    }

    void close(){
        if(closed)return;
        closed=true;
        if(pool !is null)pool.finish(true);
        pool=null;bands=null;kernel=null;snapshot=Mat8.init;
    }

    bool usesAVX2() const {return vectorized;}
    int lastBandCount() const {return active;}
    /// Retained pixel and coefficient payload, excluding destination, pool and GC overhead.
    size_t workspaceBytes() const {
        size_t n=kernel.length*double.sizeof;
        if(!snapshot.empty)n+=snapshot.pixels.length;
        foreach(ref b;bands)n+=b.buffer.length*double.sizeof+b.offsets.length*(double*).sizeof;
        return n;
    }

    void gaussianInto(const Mat8 src,ref Mat8 dst,int radius,double sigma,
                      Border mode=Border.reflect101){
        enforce(!closed && radius>=0 && radius<=256);
        if(kernel.length!=2*radius+1 || sigma!=lastSigma){
            kernel=gaussianKernel(radius,sigma);
            lastSigma=sigma;
        }
        filter(src,dst,radius,mode,false);
    }

    void boxInto(const Mat8 src,ref Mat8 dst,int radius,Border mode=Border.reflect101){
        enforce(!closed && radius>=0 && radius<=256);
        filter(src,dst,radius,mode,true);
    }

    private void filter(const Mat8 src,ref Mat8 dst,int r,Border border,bool box){
        enforce(!src.empty && border>=Border.constant && border<=Border.wrap);
        if(src.overlaps(dst)){
            src.copyTo(snapshot);
            filter(snapshot,dst,r,border,box);
            return;
        }
        dst.create(src.width,src.height,src.channels);
        if(!r){src.copyTo(dst);active=1;return;}
        int taps=2*r+1;
        int width=src.width*src.channels,h=src.height;
        enforce(width<=int.max-2*r*src.channels && h<=int.max-2*r);
        enforce(size_t(width)<=(size_t.max/double.sizeof-2*r*src.channels)/(taps+2));
        size_t count=size_t(width)*(taps+2)+2*r*src.channels;
        // Avoid parallel overhead for small images and excessive halo duplication.
        active=cast(int)min(bands.length,max(1,h/max(16,2*r)),
                             max(1L,long(width)*h/32768));
        foreach(i;0..active)bands[i].reserve(count,taps);
        auto output=dst;
        if(active==1)process(src,output,r,border,box,0);
        else foreach(i;pool.parallel(iota(0,active),1))
            process(src,output,r,border,box,i);
    }

    private void weighted(double* dst,const(double*)[] rows,int n){
        version(KiriX64){
            if(vectorized){vectorSum(dst,rows,kernel,n);return;}
        }
        scalarSum(dst,rows,kernel,n);
    }

    private void process(const Mat8 src,Mat8 dst,int r,Border border,bool box,int id){
        int first=cast(int)(long(src.height)*id/active);
        int end=cast(int)(long(src.height)*(id+1)/active);
        int c=src.channels,n=src.width*c,taps=2*r+1,pad=r*c;
        auto mem=bands[id].buffer;
        auto ring=mem[0..size_t(n)*taps];
        auto sums=mem[ring.length..ring.length+n];
        auto line=mem[ring.length+n..ring.length+size_t(2)*n+2*pad];
        auto ptrs=bands[id].offsets[0..taps];
        if(box)sums[]=0;
        int slot=0;
        foreach(y;first-r..end+r){
            auto row=ring[size_t(slot)*n..size_t(slot+1)*n];
            if(box && y>=first+r+1)sums[]-=row[];
            int v=borderIndex(y,src.height,border);
            if(v<0)row[]=0;
            else{
                auto a=src.row(v);
                foreach(i,p;a)line[pad+i]=p;
                foreach(j;0..r){
                    int l=borderIndex(j-r,src.width,border);
                    int u=borderIndex(src.width+j,src.width,border);
                    foreach(k;0..c){
                        line[j*c+k]=l<0?0:a[l*c+k];
                        line[pad+n+j*c+k]=u<0?0:a[u*c+k];
                    }
                }
                if(box){
                    foreach(k;0..c){
                        double sum=0;
                        foreach(j;0..taps)sum+=line[j*c+k];
                        row[k]=sum;
                        for(int i=c+k;i<n;i+=c){
                            sum+=line[i+2*pad]-line[i-c];
                            row[i]=sum;
                        }
                    }
                }else{
                    foreach(j,ref p;ptrs)p=line.ptr+j*c;
                    weighted(row.ptr,ptrs,n);
                }
            }
            if(box)sums[]+=row[];
            slot=(slot+1)%taps;
            if(y<first+r)continue;
            if(!box){
                foreach(j,ref p;ptrs)p=ring.ptr+size_t((slot+j)%taps)*n;
                weighted(sums.ptr,ptrs,n);
            }
            auto b=dst.row(y-r);
            double scale=box?1.0/(taps*taps):1.0;
            foreach(i,ref p;b)p=cast(ubyte)cast(int)(sums[i]*scale+0.5);
        }
    }
}

unittest {
    import kiriscope.imgproc : gaussianBlur, boxBlur;
    import std.exception : assertThrown;
    foreach(simd;[false,true]){
        auto cpu=new CpuPipeline(4,simd);
        scope(exit)cpu.close();
        Mat8 dst;
        foreach(c;1..5)foreach(w;[1,17,341]){
            int h=w==341?131:5;
            auto parent=Mat8(w+3,h,c);
            foreach(i,ref p;parent.pixels)p=cast(ubyte)(i*71+i/13);
            auto src=parent.roi(1,0,w,h);
            foreach(mode;[Border.constant,Border.replicate,Border.reflect,Border.reflect101,Border.wrap]){
                int r=w==1?6:3;
                cpu.gaussianInto(src,dst,r,1.2,mode);
                assert(dst.pixels==src.gaussianBlur(r,1.2,mode).pixels);
                auto bytes=cpu.workspaceBytes;
                cpu.boxInto(src,dst,r,mode);
                assert(bytes==cpu.workspaceBytes);
                assert(dst.pixels==src.boxBlur(r,r,mode).pixels);
            }
            if(c==4 && w==341)assert(cpu.lastBandCount==4);
            auto target=parent.roi(2,0,w,h);
            auto expected=src.boxBlur(1,1);
            cpu.boxInto(src,target,1);
            assert(target.clone.pixels==expected.pixels);
            cpu.gaussianInto(target,target,0,1);
            assert(target.clone.pixels==expected.pixels);
        }
        cpu.close();
        assertThrown(cpu.boxInto(dst,dst,2));
    }
}
