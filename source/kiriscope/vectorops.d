module kiriscope.vectorops;

import kiriscope.mat : Mat8,pixelCast;
import kiriscope.imgproc : Border,borderIndex;
import std.algorithm : min,max;
import std.exception : enforce;
import std.math : isFinite;

version(LDC) version(X86_64) version=Vector64;
version(Vector64){
    import core.cpuid : avx2;
    import core.simd : double4,ubyte32;
    import ldc.simd : loadUnaligned,storeUnaligned;
    import ldc.attributes : target;
    pragma(LDC_intrinsic,"llvm.umax.v32i8") private ubyte32 vmax(ubyte32,ubyte32);
    pragma(LDC_intrinsic,"llvm.umin.v32i8") private ubyte32 vmin(ubyte32,ubyte32);

    @target("avx2")
    private int blend(double* a,double* b,double t,int n){
        double4 u=1-t,v=t;
        int i;
        for(;i<=n-4;i+=4)
            storeUnaligned!double4(u*loadUnaligned!double4(a+i)+v*loadUnaligned!double4(b+i),a+i);
        return i;
    }

    @target("avx2")
    private int accumulate(double* a,double* b,double weight,int n){
        double4 w=weight;
        int i;
        for(;i<=n-4;i+=4)
            storeUnaligned!double4(loadUnaligned!double4(a+i)+w*loadUnaligned!double4(b+i),a+i);
        return i;
    }

    @target("avx2")
    private int combine(ubyte* a,const(ubyte)* b,bool dilate,int n){
        int i;
        for(;i<=n-32;i+=32){
            auto x=loadUnaligned!ubyte32(a+i),y=loadUnaligned!ubyte32(b+i);
            storeUnaligned!ubyte32(dilate?vmax(x,y):vmin(x,y),a+i);
        }
        return i;
    }
}

private struct Axis {int l,h; double t;}
private Axis coord(int i,int from,int to){
    double x=max(0.0,(double(i)+0.5)*from/to-0.5);
    int l=cast(int)x;
    return Axis(l,min(l+1,from-1),x-l);
}

/// Reusable per-stream scratch. Supports strided views and overlapping output.
final class VectorFilters {
    private bool simd;
    private double[] a,b;
    private int[] accum;
    private int oldW,oldSrc;
    private Axis[] cols;
    private Mat8 tmp,backup;
    private ubyte[] padded;

    this(bool allowSIMD=true){
        version(Vector64)simd=allowSIMD && avx2;
    }
    bool usesAVX2() const {return simd;}

    void resizeInto(const Mat8 src,ref Mat8 dst,int w,int h){
        enforce(!src.empty);
        if(src.overlaps(dst)){
            src.copyTo(backup);
            resizeInto(backup,dst,w,h);
            return;
        }
        int c=src.channels;
        dst.create(w,h,c);
        int n=w*c;
        if(a.length<n)a.length=n;
        if(b.length<n)b.length=n;
        if(cols.length<w)cols.length=w;
        if(oldW!=w || oldSrc!=src.width){
            foreach(x;0..w)cols[x]=coord(x,src.width,w);
            oldW=w;oldSrc=src.width;
        }
        int last=-1;
        foreach(y;0..h){
            auto v=coord(y,src.height,h);
            if(last==v.l){
                auto swap=a;a=b;b=swap;
            }else horizontal(src.row(v.l),a,w,c);
            horizontal(src.row(v.h),b,w,c);
            last=v.h;
            int i;
            version(Vector64)if(simd)i=blend(a.ptr,b.ptr,v.t,n);
            for(;i<n;i++)a[i]=(1-v.t)*a[i]+v.t*b[i];
            foreach(j,ref p;dst.row(y))p=cast(ubyte)cast(int)(a[j]+0.5);
        }
    }
    private void horizontal(const(ubyte)[] row,double[] line,int w,int c){
        if(c==1){
            foreach(x;0..w){
                auto u=cols[x];
                line[x]=(1-u.t)*row[u.l]+u.t*row[u.h];
            }
            return;
        }
        foreach(x;0..w){
            auto u=cols[x];
            foreach(k;0..c)line[x*c+k]=(1-u.t)*row[u.l*c+k]+u.t*row[u.h*c+k];
        }
    }

    // Five-point stencils include the Laplacian and its high-boost variants.
    private void cross3(const Mat8 src,ref Mat8 dst,const(double)[] k){
        int c=src.channels,n=src.width*c;
        int up=cast(int)k[1],left=cast(int)k[3],middle=cast(int)k[4],
            right=cast(int)k[5],down=cast(int)k[7];
        foreach(y;0..src.height){
            auto a=src.row(borderIndex(y-1,src.height,Border.reflect101));
            auto b=src.row(y);
            auto d=src.row(borderIndex(y+1,src.height,Border.reflect101));
            auto row=dst.row(y);
            foreach(i;c..n-c){
                int v=up*a[i]+left*b[i-c]+middle*b[i]+right*b[i+c]+down*d[i];
                row[i]=cast(ubyte)(v<0?0:v>255?255:v);
            }
            foreach(i;0..c){
                int j=n-c+i;
                int u=up*a[i]+(left+right)*b[i+c]+middle*b[i]+down*d[i];
                int v=up*a[j]+(left+right)*b[j-c]+middle*b[j]+down*d[j];
                row[i]=cast(ubyte)min(255,max(0,u));
                row[j]=cast(ubyte)min(255,max(0,v));
            }
        }
    }

    // Integer coefficients with a proven bound on every partial sum.
    private void integralFilter(const Mat8 src,ref Mat8 dst,const(double)[] kernel,int kw,int kh){
        int c=src.channels,n=src.width*c,pad=(kw/2)*c;
        if(accum.length<n)accum.length=n;
        if(padded.length<n+2*pad)padded.length=n+2*pad;
        foreach(y;0..src.height){
            accum[0..n]=0;
            foreach(j;0..kh){
                auto row=src.row(borderIndex(long(y)+j-kh/2,src.height,Border.reflect101));
                padded[pad..pad+n]=row[];
                foreach(x;0..kw/2)foreach(k;0..c){
                    padded[x*c+k]=row[borderIndex(x-kw/2,src.width,Border.reflect101)*c+k];
                    padded[n+pad+x*c+k]=row[borderIndex(src.width+x,src.width,Border.reflect101)*c+k];
                }
                foreach(x;0..kw){
                    int t=cast(int)kernel[j*kw+x];
                    if(!t)continue;
                    auto input=padded[x*c..x*c+n];
                    foreach(i;0..n)accum[i]+=t*input[i];
                }
            }
            foreach(i,ref p;dst.row(y))p=cast(ubyte)min(255,max(0,accum[i]));
        }
    }

    /// Mathematical convolution of an odd centered kernel, reflect101.
    void convolveInto(const Mat8 src,ref Mat8 dst,const(double)[] kernel,int kw){
        import std.algorithm : reverse;
        auto flipped=kernel.dup;
        reverse(flipped);
        filterInto(src,dst,flipped,kw);
    }

    /// Centered correlation, reflect101, as in filter2D.
    void filterInto(const Mat8 src,ref Mat8 dst,const(double)[] kernel,int kw){
        enforce(!src.empty && kw>0 && kw%2 && kernel.length%kw==0 &&
                kernel.length/kw%2 && kernel.length<=int.max);
        foreach(t;kernel)enforce(isFinite(t));
        if(src.overlaps(dst)){
            src.copyTo(backup);
            filterInto(backup,dst,kernel,kw);
            return;
        }
        int w=src.width,c=src.channels,n=w*c,rx=kw/2,kh=cast(int)(kernel.length/kw);
        enforce(kw-1<=(int.max-n)/c);
        dst.create(w,src.height,c);
        if(a.length<n)a.length=n;
        import std.math : abs;
        double bound=0;
        foreach(v;kernel){
            bound+=abs(v);
            if(bound>int.max/255 || v!=cast(int)v){bound=-1;break;}
        }
        if(bound>=0 && kw==3 && kh==3 && w>=2 &&
           !kernel[0] && !kernel[2] && !kernel[6] && !kernel[8]){
            cross3(src,dst,kernel);return;
        }
        if(bound>=0){integralFilter(src,dst,kernel,kw,kh);return;}
        int len=n+(kw-1)*c;
        if(b.length<len)b.length=len;
        foreach(y;0..src.height){
            a[0..n]=0;
            foreach(j;0..kh){
                auto row=src.row(borderIndex(long(y)+j-kh/2,src.height,Border.reflect101));
                foreach(i,p;row)b[rx*c+i]=p;
                foreach(x;0..rx)foreach(k;0..c){
                    b[x*c+k]=row[borderIndex(x-rx,w,Border.reflect101)*c+k];
                    b[n+(rx+x)*c+k]=row[borderIndex(w+x,w,Border.reflect101)*c+k];
                }
                foreach(x;0..kw){
                    double t=kernel[j*kw+x];
                    if(t==0)continue;
                    int i;
                    version(Vector64)if(simd)i=accumulate(a.ptr,b.ptr+x*c,t,n);
                    for(;i<n;i++)a[i]+=t*b[i+x*c];
                }
            }
            foreach(i,ref p;dst.row(y))p=pixelCast!ubyte(a[i]);
        }
    }

    private void reduce(ubyte[] dst,const(ubyte)[] src,bool dilate){
        int i;
        version(Vector64)if(simd)i=combine(dst.ptr,src.ptr,dilate,cast(int)dst.length);
        for(;i<dst.length;i++)dst[i]=dilate?max(src[i],dst[i]):min(src[i],dst[i]);
    }

    /// Square dilation or erosion with replicated edges.
    void morphInto(const Mat8 src,ref Mat8 dst,int r,bool dilate){
        enforce(!src.empty && r>=0 && r<=65535);
        int w=src.width,h=src.height,c=src.channels,n=w*c;
        enforce(n<=int.max-2*r*c);
        tmp.create(w,h,c);
        int len=n+2*r*c;
        if(padded.length<len)padded.length=len;
        foreach(y;0..h){
            auto row=src.row(y),line=tmp.row(y);
            padded[r*c..r*c+n]=row[];
            foreach(x;0..r)foreach(k;0..c){
                padded[x*c+k]=row[k];
                padded[r*c+n+x*c+k]=row[n-c+k];
            }
            line[]=row[];
            foreach(x;0..2*r+1)if(x!=r)reduce(line,padded[x*c..x*c+n],dilate);
        }
        dst.create(w,h,c);
        foreach(y;0..h){
            auto row=dst.row(y);
            row[]=tmp.row(y)[];
            foreach(j;max(0,y-r)..min(long(h),long(y)+r+1))
                if(j!=y)reduce(row,tmp.row(cast(int)j),dilate);
        }
    }
}

unittest {
    import kiriscope.geometry : resize;
    import kiriscope.imgproc : filter2D,morphology,Morphology;
    foreach(flag;[true,false])foreach(c;1..5){
        auto f=new VectorFilters(flag);
        auto parent=Mat8(41,13,c);
        foreach(i,ref p;parent.pixels)p=cast(ubyte)(i*43);
        auto s=parent.roi(1,1,37,11);
        Mat8 d;
        foreach(w;[1,17,51]){
            f.resizeInto(s,d,w,w);
            assert(d.pixels==s.resize(w,w).pixels);
        }
        double[] k=[0,-1,0,-1,5,-1,0,-1,0];
        f.filterInto(s,d,k,3);
        assert(d.pixels==filter2D!ubyte(s,k,3).pixels);
        foreach(m;[false,true]){
            f.morphInto(s,d,2,m);
            assert(d.pixels==s.morphology(m?Morphology.dilate:Morphology.erode,2,2).pixels);
        }
        double[] edge=[1.0,0.0,0.0];
        auto shifted=filter2D!ubyte(s,[0.0,0.0,1.0],3);
        f.convolveInto(s,s,edge,3);
        assert(s.clone.pixels==shifted.pixels);
        auto one=Mat8(1,1,c);
        one.pixels[]=213;
        f.morphInto(one,one,4,true);
        assert(one.pixels[0]==213);
    }
}

unittest {
    import kiriscope.imgproc : filter2D;
    auto f=new VectorFilters();
    Mat8 dst;
    foreach(w;[1,2,7,61])foreach(c;1..5){
        auto src=Mat8(w,3,c);
        foreach(i,ref p;src.pixels)p=cast(ubyte)(i*73);
        foreach(k;[[0.,-3.,0.,1.,2.,4.,0.,-2.,0.],
                   [1.,0.,1.,-2.,0.,-2.,1.,0.,1.],
                   [0.,0.5,0.,0.,0.5,0.,0.,0.,0.],
                   [1e7,0.,0.,0.,-1e7,0.,0.,0.,0.]]){
            f.filterInto(src,dst,k,3);
            assert(dst.pixels==filter2D!ubyte(src,k,3).pixels);
        }
    }
}
