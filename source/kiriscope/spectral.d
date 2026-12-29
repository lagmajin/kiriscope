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

/// Reusable double precision FFT. One caller per plan.
final class FourierPlan {
    private size_t n,m;
    private SpectrumValue[] roots,chirp,kernel,temp;
    private size_t[] reverse;
    private FourierPlan inner;
    private size_t factor;
    this(size_t length){
        enforce(length && length<=int.max && length<=size_t.max/64);
        n=m=length;
        if(n&(n-1)){
            // Split off short odd factors first to leave radix-2 tails intact.
            foreach(r;[5,3,7,2])if(n%r==0){
                factor=r;
                inner=new FourierPlan(n/r);
                roots=new SpectrumValue[n];
                foreach(i,ref v;roots)v=phase(-2*PI*i/n);
                temp=new SpectrumValue[n];
                return;
            }
            m=1;
            while(m<2*n-1)m*=2;
        }
        roots=new SpectrumValue[m/2];
        foreach(i,ref r;roots)r=phase(-2*PI*i/m);
        reverse=new size_t[m];
        foreach(i;1..m)reverse[i]=(reverse[i>>1]>>1)|((i&1)*(m>>1));
        if(m!=n){
            // Bluestein: cyclic convolution with a mirrored chirp.
            chirp=new SpectrumValue[n];
            temp=new SpectrumValue[m];
            kernel=new SpectrumValue[m];
            kernel[]=SpectrumValue(0,0);
            foreach(i,ref v;chirp){
                v=phase(-PI*((ulong(i)*i)%(2*n))/n);
                kernel[i]=conj(v);
                if(i)kernel[m-i]=kernel[i];
            }
            radix(kernel);
        }
    }
    private void radix(SpectrumValue[] z){
        foreach(i,j;reverse)if(i<j)swap(z[i],z[j]);
        for(size_t half=1;half<m;half*=2){
            size_t step=m/(2*half);
            for(size_t base=0;base<m;base+=2*half){
                foreach(k;0..half){
                    auto w=roots[k*step],u=z[base+k],v=z[base+k+half];
                    double x=w.re*v.re-w.im*v.im,y=w.re*v.im+w.im*v.re;
                    z[base+k]=SpectrumValue(u.re+x,u.im+y);
                    z[base+k+half]=SpectrumValue(u.re-x,u.im-y);
                }
            }
        }
    }
    private void mixed(SpectrumValue[] z){
        size_t span=n/factor;
        foreach(j;0..factor){
            auto block=temp[j*span..(j+1)*span];
            foreach(i,ref v;block)v=z[i*factor+j];
            inner.run(block);
        }
        foreach(k;0..span)foreach(l;0..factor){
            size_t index=l*span+k,angle=index;
            auto sum=temp[k];
            foreach(j;1..factor){
                auto v=temp[j*span+k],w=roots[angle];
                sum.re+=v.re*w.re-v.im*w.im;
                sum.im+=v.re*w.im+v.im*w.re;
                angle+=index;
                if(angle>=n)angle-=n;
            }
            z[index]=sum;
        }
    }
    void run(SpectrumValue[] z,bool inverse=false){
        enforce(z.length==n);
        if(inverse)foreach(ref x;z)x=conj(x);
        if(inner !is null)mixed(z);
        else if(n==m)radix(z);
        else{
            foreach(i,x;z)temp[i]=x*chirp[i];
            temp[n..$]=SpectrumValue(0,0);
            radix(temp);
            foreach(i,ref x;temp)x=conj(x*kernel[i]);
            radix(temp);
            foreach(i,ref x;z)x=conj(temp[i])*chirp[i]/double(m);
        }
        if(inverse)foreach(ref x;z)x=conj(x)/double(n);
    }
}

void fftInPlace(SpectrumValue[] data,bool inverse=false){
    (new FourierPlan(data.length)).run(data,inverse);
}

void fft2InPlace(SpectrumValue[] data,int w,int h,bool inverse=false){
    enforce(w>0 && h>0 && size_t(w)<=size_t.max/h && data.length==size_t(w)*h);
    auto a=new FourierPlan(w),b=w==h?a:new FourierPlan(h);
    auto col=new SpectrumValue[h];
    foreach(y;0..h)a.run(data[size_t(y)*w..size_t(y+1)*w],inverse);
    foreach(x;0..w){
        foreach(y;0..h)col[y]=data[size_t(y)*w+x];
        b.run(col,inverse);
        foreach(y;0..h)data[size_t(y)*w+x]=col[y];
    }
}

private final class CosinePlan {
    FourierPlan fft;
    SpectrumValue[] z,rot;
    double scale;
    this(int n){
        fft=new FourierPlan(n);
        z=new SpectrumValue[n];
        rot=new SpectrumValue[n];
        foreach(i,ref r;rot)r=phase(-PI*i/(2.0*n));
        scale=sqrt(2.0/n);
    }
    void run(double[] row,bool inverse){
        auto n=row.length;
        // Even samples forward, odd samples in reverse. One N-point FFT.
        if(!inverse){
            foreach(i,x;row)z[i%2?n-1-i/2:i/2]=SpectrumValue(x,0);
            fft.run(z);
            foreach(i,ref x;row)x=(z[i]*rot[i]).re*scale;
            row[0]/=sqrt(2.0);
        }else{
            z[0]=SpectrumValue(row[0]*sqrt(double(n)),0);
            foreach(i;1..n)z[i]=SpectrumValue(row[i],-row[n-i])*conj(rot[i])/scale;
            fft.run(z,true);
            foreach(i,ref x;row)x=z[i%2?n-1-i/2:i/2].re;
        }
    }
}

Mat64f dct2(const Mat64f src,bool inverse=false){
    enforce(!src.empty && src.channels==1);
    int w=src.width,h=src.height;
    auto a=new CosinePlan(w),b=w==h?a:new CosinePlan(h);
    auto dst=src.clone();
    auto col=new double[h];
    foreach(y;0..h)a.run(dst.row(y),inverse);
    foreach(x;0..w){
        foreach(y;0..h)col[y]=dst.row(y)[x];
        b.run(col,inverse);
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
    assertThrown(fftInPlace(z[0..0]));
    foreach(n;[1,3,5,6,7,14,15,17,22,29,35,45,64,77,90]){
        auto v=Mat64f(n,1);
        auto values=new SpectrumValue[n];
        foreach(i,ref p;v.pixels){p=double(i)+1;values[i]=SpectrumValue(p,0);}
        auto d=v.dct2;
        fftInPlace(values);
        foreach(k;0..n){
            double sum=0;
            auto f=SpectrumValue(0,0);
            foreach(i,x;v.pixels){
                sum+=x*cos(PI*(i+0.5)*k/n);
                f+=x*phase(-2*PI*i*k/n);
            }
            assert(abs(sum*sqrt((k?2.0:1.0)/n)-d.pixels[k])<1e-9);
            assert(abs(f.re-values[k].re)<1e-9 && abs(f.im-values[k].im)<1e-9);
        }
        fftInPlace(values,true);
        auto restored=d.dct2(true);
        foreach(i,x;v.pixels){
            assert(abs(restored.pixels[i]-x)<1e-9);
            assert(abs(values[i].re-x)<1e-9);
        }
    }
}
