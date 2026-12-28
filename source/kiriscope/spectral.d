module kiriscope.spectral;

import std.complex : Complex,conj;
import std.math : PI,sin,cos,sqrt;
import std.exception : enforce;
import std.algorithm : swap;
import kiriscope.mat : Mat64f;

alias SpectrumValue=Complex!double;

private SpectrumValue phase(double theta){
    return SpectrumValue(cos(theta),sin(theta));
}

/// Radix-2 Cooley-Tukey. Forward is unscaled, inverse divides by length.
void fftInPlace(SpectrumValue[] data,bool inverse=false){
    size_t n=data.length;
    enforce(n && !(n&(n-1)),"FFT length must be a power of two");
    size_t j;
    foreach(i;1..n){
        size_t bit=n>>1;
        while(j&bit){j^=bit;bit>>=1;}
        j^=bit;
        if(i<j)swap(data[i],data[j]);
    }
    for(size_t span=2;span<=n;span*=2){
        auto step=phase((inverse?2:-2)*PI/span);
        for(size_t base=0;base<n;base+=span){
            auto w=SpectrumValue(1,0);
            foreach(k;0..span/2){
                size_t i=base+k;
                auto a=data[i],b=data[i+span/2]*w;
                data[i]=a+b;data[i+span/2]=a-b;
                w*=step;
            }
        }
    }
    if(inverse)foreach(ref v;data)v/=double(n);
}

private void check(int w,int h){
    enforce(w>0 && h>0 && !(w&(w-1)) && !(h&(h-1)),"Expected power-of-two axes");
}

/// Contiguous row-major complex plane.
void fft2InPlace(SpectrumValue[] data,int w,int h,bool inverse=false){
    check(w,h);
    enforce(size_t(w)<=size_t.max/h && data.length==size_t(w)*h);
    auto col=new SpectrumValue[h];
    foreach(y;0..h)fftInPlace(data[size_t(y)*w..size_t(y+1)*w],inverse);
    foreach(x;0..w){
        foreach(y;0..h)col[y]=data[size_t(y)*w+x];
        fftInPlace(col,inverse);
        foreach(y;0..h)data[size_t(y)*w+x]=col[y];
    }
}

// Even extension. Undo the half-sample phase before normalization.
private void cosine(double[] row,SpectrumValue[] work,const(SpectrumValue)[] rotations,bool inverse){
    auto n=row.length;
    auto z=work[0..2*n];
    double scale=sqrt(2.0/n);
    if(!inverse){
        foreach(i,v;row)z[i]=z[$-1-i]=SpectrumValue(v,0);
        fftInPlace(z);
        foreach(i,ref v;row)v=(z[i]*rotations[i]).re*scale*0.5;
        row[0]/=sqrt(2.0);
    }else{
        z[0]=SpectrumValue(row[0]*2*sqrt(double(n)),0);
        z[n]=SpectrumValue(0,0);
        foreach(i;1..n){
            z[i]=rotations[i]*(row[i]*2/scale);
            z[$-i]=conj(z[i]);
        }
        fftInPlace(z,true);
        foreach(i,ref v;row)v=z[i].re;
    }
}

/// Orthonormal DCT-II or its inverse (DCT-III).
Mat64f dct2(const Mat64f src,bool inverse=false){
    import std.algorithm : max;
    enforce(src.channels==1);
    int w=src.width,h=src.height;
    check(w,h);
    auto dst=src.clone();
    auto work=new SpectrumValue[size_t(2)*max(w,h)];
    auto col=new double[h];
    auto rotations=new SpectrumValue[max(w,h)];
    void prepare(int n){
        foreach(i;0..n)rotations[i]=phase((inverse?PI:-PI)*i/(2.0*n));
    }
    prepare(w);
    foreach(y;0..h)cosine(dst.row(y),work,rotations,inverse);
    if(h!=w)prepare(h);
    foreach(x;0..w){
        foreach(y;0..h)col[y]=dst.row(y)[x];
        cosine(col,work,rotations,inverse);
        foreach(y;0..h)dst.row(y)[x]=col[y];
    }
    return dst;
}

unittest {
    import std.math : abs;
    import std.exception : assertThrown;
    auto src=Mat64f(8,4);
    auto z=new SpectrumValue[32];
    foreach(i,ref x;src.pixels){x=i;z[i]=SpectrumValue(x,1);}
    fft2InPlace(z,8,4);
    assert(z[0].re==496 && z[0].im==32);
    fft2InPlace(z,8,4,true);
    auto dst=src.dct2.dct2(true);
    foreach(i,x;dst.pixels){
        assert(abs(x-i)<1e-10);
        assert(abs(z[i].re-i)<1e-10 && abs(z[i].im-1)<1e-10);
    }
    assertThrown(fftInPlace(z[0..3]));
}
