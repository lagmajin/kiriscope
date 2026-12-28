module kiriscope.imgproc;
import kiriscope.mat;
import std.exception : enforce;
import std.algorithm : min, max;
import std.math : isFinite, floor, abs;

/// ROI boundaries are isolated. constant returns index -1 outside the image.
enum Border { constant, replicate, reflect, reflect101, wrap }
int borderIndex(long x,int n,Border mode) {
    enforce(n>0 && mode<=Border.wrap);
    if(x>=0 && x<n)return cast(int)x;
    if(mode==Border.constant)return -1;
    if(n==1)return 0;
    if(mode==Border.replicate)return x<0?0:n-1;
    long period=mode==Border.wrap?n:2L*n-(mode==Border.reflect101?2:0);
    x%=period;
    if(x<0)x+=period;
    return cast(int)(x<n?x:period-x-(mode==Border.reflect?1:0));
}

enum ColorConversion { rgbToGray, bgrToGray, swapRB, grayToRGB, grayToRGBA, addAlpha, dropAlpha }
Mat!T cvtColor(T)(const Mat!T src,ColorConversion op) {
    import std.traits : isFloatingPoint;
    int c=src.channels,d;
    final switch(op){
        case ColorConversion.rgbToGray:
        case ColorConversion.bgrToGray: enforce(c==3||c==4);d=1;break;
        case ColorConversion.swapRB: enforce(c==3||c==4);d=c;break;
        case ColorConversion.grayToRGB: enforce(c==1);d=3;break;
        case ColorConversion.grayToRGBA: enforce(c==1);d=4;break;
        case ColorConversion.addAlpha: enforce(c==3);d=4;break;
        case ColorConversion.dropAlpha: enforce(c==4);d=3;break;
    }
    static if(is(T==ubyte)){
        if(c==3 && op==ColorConversion.rgbToGray){
            auto gray=Mat8(src.width,src.height);
            foreach(y;0..src.height){
                auto a=src.row(y),b=gray.row(y);
                foreach(x,ref v;b){
                    auto i=x*3;
                    v=cast(ubyte)((9798*a[i]+19235*a[i+1]+3735*a[i+2]+16384)>>15);
                }
            }
            return gray;
        }
    }
    static if(isFloatingPoint!T)enum T opaque=1;
    else enum T opaque=T.max;
    auto dst=Mat!T(src.width,src.height,d);
    foreach(y;0..src.height){
        auto a=src.row(y),b=dst.row(y);
        foreach(x;0..src.width){
            int i=x*c,j=x*d;
            if(d==1){
                int r=op==ColorConversion.rgbToGray?0:2;
                static if(is(T==ubyte)||is(T==ushort))
                    b[j]=cast(T)((9798L*a[i+r]+19235L*a[i+1]+3735L*a[i+2-r]+16384)>>15);
                else b[j]=pixelCast!T(0.299*a[i+r]+0.587*a[i+1]+0.114*a[i+2-r]);
            }else{
                int r=op==ColorConversion.swapRB?2:0;
                b[j]=a[i+r];b[j+1]=a[i+(c==1?0:1)];b[j+2]=a[i+(c==1?0:2-r)];
                if(d==4)b[j+3]=c==4?a[i+3]:opaque;
            }
        }
    }
    return dst;
}

Mat!T addWeighted(T)(const Mat!T a,double alpha,const Mat!T b,double beta,double bias=0) {
    requireSame(a,b);
    auto dst=Mat!T(a.width,a.height,a.channels);
    foreach(y;0..a.height){
        auto p=a.row(y),q=b.row(y),r=dst.row(y);
        foreach(i,v;p)r[i]=pixelCast!T(alpha*v+beta*q[i]+bias);
    }
    return dst;
}

Mat!T absDiff(T)(const Mat!T a,const Mat!T b){
    requireSame(a,b);
    auto dst=Mat!T(a.width,a.height,a.channels);
    foreach(y;0..a.height){
        auto p=a.row(y),q=b.row(y),r=dst.row(y);
        foreach(i,v;p)r[i]=pixelCast!T(abs(double(v)-q[i]));
    }
    return dst;
}

Mat8 binaryMask(T)(const Mat!T src,double threshold,bool inverse=false){
    enforce(src.channels==1);
    auto dst=Mat8(src.width,src.height);
    foreach(y;0..src.height){
        auto b=dst.row(y);
        auto a=src.row(y);
        static if(is(T==ubyte)){
            if(threshold>=0 && threshold<255){
                ubyte level=cast(ubyte)threshold;
                if(inverse)foreach(i,p;a)b[i]=p<=level?255:0;
                else foreach(i,p;a)b[i]=p>level?255:0;
                continue;
            }
        }
        foreach(i,p;a)b[i]=(p>threshold)!=inverse?255:0;
    }
    return dst;
}

Mat8 equalizeHist(const Mat8 src){
    enforce(src.channels==1);
    auto bins=src.histogram();
    size_t first;
    while(!bins[first])first++;
    auto total=size_t(src.width)*src.height;
    if(total==bins[first])return src.clone();
    ubyte[256] table;
    size_t count;
    foreach(i;first+1..256){
        count+=bins[i];
        table[i]=pixelCast!ubyte(255.0*count/(total-bins[first]));
    }
    auto dst=Mat8(src.width,src.height);
    foreach(y;0..src.height){
        auto b=dst.row(y);
        foreach(i,p;src.row(y))b[i]=table[p];
    }
    return dst;
}

/// Correlation with a centered odd kernel. U is the destination scalar type.
Mat!U filter2D(U,T)(const Mat!T src,const(double)[] kernel,int kw,
        Border mode=Border.reflect101,double delta=0,double outside=0) {
    enforce(kw>0 && kw%2 && kernel.length%kw==0 && kernel.length/kw<=int.max);
    int kh=cast(int)(kernel.length/kw);
    enforce(kh%2==1);
    auto dst=Mat!U(src.width,src.height,src.channels);
    foreach(y;0..src.height){
        auto b=dst.row(y);
        foreach(x;0..src.width)foreach(k;0..src.channels){
            double sum=delta;
            foreach(j;0..kh){
                int v=borderIndex(long(y)+j-kh/2,src.height,mode);
                foreach(i;0..kw){
                    int u=borderIndex(long(x)+i-kw/2,src.width,mode);
                    sum+=kernel[size_t(j)*kw+i]*(u<0||v<0?outside:src[v,u,k]);
                }
            }
            b[x*src.channels+k]=pixelCast!U(sum);
        }
    }
    return dst;
}

/// Reusable double precision intermediate. No partial overlap with scratch.
struct FilterWorkspace {
    private Mat64f tmp;
    private double[] sums;

    void separableInto(U,T)(const Mat!T src,ref Mat!U dst,const(double)[] kx,
                            const(double)[] ky,Border mode=Border.reflect101,double delta=0){
        enforce(kx.length%2 && ky.length%2 && kx.length<=int.max && ky.length<=int.max);
        int w=src.width,h=src.height,c=src.channels;
        int rx=cast(int)(kx.length/2),ry=cast(int)(ky.length/2);
        tmp.create(w,h,c);
        foreach(y;0..h){
            auto a=src.row(y),b=tmp.row(y);
            b[]=0;
            foreach(i,weight;kx){
                int shift=cast(int)i-rx;
                int start=min(w,max(0,-shift)), end=max(start,min(w,cast(int)min(int.max,long(w)-shift)));
                foreach(x;0..start){
                    int u=borderIndex(long(x)+shift,w,mode);
                    if(u>=0)foreach(k;0..c)b[x*c+k]+=weight*a[u*c+k];
                }
                if(start<end){
                    int offset=shift*c;
                    foreach(j;start*c..end*c)b[j]+=weight*a[j+offset];
                }
                foreach(x;end..w){
                    int u=borderIndex(long(x)+shift,w,mode);
                    if(u>=0)foreach(k;0..c)b[x*c+k]+=weight*a[u*c+k];
                }
            }
        }
        dst.create(w,h,c);
        if(sums.length<w*c)sums.length=w*c;
        auto acc=sums[0..w*c];
        foreach(y;0..h){
            acc[]=delta;
            foreach(i,weight;ky){
                int v=borderIndex(long(y)+cast(long)i-ry,h,mode);
                if(v<0)continue;
                auto a=tmp.row(v);
                foreach(j,ref s;acc)s+=a[j]*weight;
            }
            auto b=dst.row(y);
            foreach(j,s;acc)b[j]=pixelCast!U(s);
        }
    }
}

double[] gaussianKernel(int radius,double sigma){
    import std.math : exp;
    enforce(radius>=0 && radius<=65535 && sigma>0 && isFinite(sigma));
    auto kernel=new double[2*radius+1];
    double norm=0;
    foreach(i,ref v;kernel){
        double x=(cast(int)i-radius)/sigma;
        v=exp(-0.5*x*x);
        norm+=v;
    }
    foreach(ref v;kernel)v/=norm;
    return kernel;
}

Mat!T gaussianBlur(T)(const Mat!T src,int radius,double sigma,Border mode=Border.reflect101){
    auto kernel=gaussianKernel(radius,sigma);
    FilterWorkspace work;
    Mat!T dst;
    work.separableInto(src,dst,kernel,kernel,mode);
    return dst;
}

Mat32f sobel(T)(const Mat!T src,bool vertical=false,Border mode=Border.reflect101){
    static if(is(T==ubyte)){
        if(src.channels==1 && src.width>=3 && mode==Border.reflect101){
            int w=src.width,h=src.height;
            auto fast=Mat32f(w,h);
            foreach(y;0..h){
                auto a=src.row(borderIndex(y-1,h,mode)),b=src.row(y);
                auto c=src.row(borderIndex(y+1,h,mode)),d=fast.row(y);
                if(vertical){
                    foreach(x;1..w-1)d[x]=(c[x-1]+2*c[x]+c[x+1])-(a[x-1]+2*a[x]+a[x+1]);
                    d[0]=2*(c[0]+c[1]-a[0]-a[1]);
                    d[w-1]=2*(c[w-2]+c[w-1]-a[w-2]-a[w-1]);
                }else{
                    foreach(x;1..w-1)d[x]=(a[x+1]+2*b[x+1]+c[x+1])-(a[x-1]+2*b[x-1]+c[x-1]);
                    d[0]=d[w-1]=0;
                }
            }
            return fast;
        }
    }
    immutable double[3] diff=[-1,0,1],smooth=[1,2,1];
    FilterWorkspace work;
    Mat32f dst;
    work.separableInto(src,dst,vertical?smooth[]:diff[],vertical?diff[]:smooth[],mode);
    return dst;
}

/// Rectangular mean. Sliding sums avoid re-reading the full window per pixel.
Mat!T boxBlur(T)(const Mat!T src,int rx,int ry,Border mode=Border.reflect101){
    enforce(rx>=0 && ry>=0 && rx<=65535 && ry<=65535);
    int w=src.width,h=src.height,c=src.channels;
    auto tmp=Mat64f(w,h,c);
    auto dst=Mat!T(w,h,c);
    double divisor=(2.0*rx+1)*(2.0*ry+1);
    foreach(y;0..h){
        auto a=src.row(y),b=tmp.row(y);
        foreach(k;0..c){
            double sum=0;
            foreach(i;-rx..rx+1){
                int u=borderIndex(i,w,mode);
                if(u>=0)sum+=a[u*c+k];
            }
            foreach(x;0..w){
                b[x*c+k]=sum;
                int left=borderIndex(long(x)-rx,w,mode),right=borderIndex(long(x)+rx+1,w,mode);
                if(left>=0)sum-=a[left*c+k];
                if(right>=0)sum+=a[right*c+k];
            }
        }
    }
    auto sums=new double[w*c];sums[]=0;
    foreach(i;-ry..ry+1){
        int v=borderIndex(i,h,mode);
        if(v>=0)sums[]+=tmp.row(v)[];
    }
    foreach(y;0..h){
        auto b=dst.row(y);
        foreach(j,s;sums)b[j]=pixelCast!T(s/divisor);
        int top=borderIndex(long(y)-ry,h,mode),bottom=borderIndex(long(y)+ry+1,h,mode);
        if(top>=0)sums[]-=tmp.row(top)[];
        if(bottom>=0)sums[]+=tmp.row(bottom)[];
    }
    return dst;
}

enum Morphology { erode, dilate, open, close, gradient }

// Small windows: contiguous min/max scans avoid the data-dependent queue.
private Mat8 smallExtrema(bool high)(const Mat8 src,int rx,int ry,Border mode,ubyte outside){
    int w=src.width,h=src.height,c=src.channels;
    auto tmp=Mat8(w,h,c),dst=Mat8(w,h,c);
    foreach(y;0..h){
        auto a=src.row(y),b=tmp.row(y);
        b[]=a[];
        foreach(d;-rx..rx+1){
            if(!d)continue;
            int start=max(0,-d),end=w-max(0,d),offset=d*c;
            foreach(j;start*c..end*c){
                auto v=a[j+offset];
                static if(high)b[j]=b[j]>v?b[j]:v;
                else b[j]=b[j]<v?b[j]:v;
            }
            foreach(j;0..abs(d)){
                int x=d<0?j:end+j;
                int u=borderIndex(long(x)+d,w,mode);
                foreach(k;0..c){
                    ubyte v=u<0?outside:a[u*c+k];
                    auto p=&b[x*c+k];
                    static if(high)*p=max(*p,v);
                    else *p=min(*p,v);
                }
            }
        }
    }
    foreach(y;0..h){
        auto b=dst.row(y);
        b[]=tmp.row(y)[];
        foreach(d;-ry..ry+1){
            if(!d)continue;
            int v=borderIndex(long(y)+d,h,mode);
            if(v<0){
                foreach(ref p;b){
                    static if(high)p=max(p,outside);
                    else p=min(p,outside);
                }
            }else{
                auto a=tmp.row(v);
                foreach(j,ref p;b){
                    static if(high)p=p>a[j]?p:a[j];
                    else p=p<a[j]?p:a[j];
                }
            }
        }
    }
    return dst;
}

/// Sliding monotonic queue. Dilation and erosion operate on each channel separately.
private Mat!T extrema(T)(const Mat!T src,int rx,int ry,bool high,Border mode,T outside){
    int w=src.width,h=src.height,c=src.channels;
    static if(is(T==ubyte)){
        if(rx<=4 && ry<=4 && rx<w)
            return high?smallExtrema!true(src,rx,ry,mode,outside):smallExtrema!false(src,rx,ry,mode,outside);
    }
    auto tmp=Mat!T(w,h,c),dst=Mat!T(w,h,c);
    int capacity=max(w+2*rx,h+2*ry);
    auto positions=new int[capacity];
    auto values=new T[capacity];
    foreach(axis;0..2){
        int radius=axis?ry:rx, size=axis?h:w;
        foreach(line;0..(axis?w:h))foreach(k;0..c){
            int first=0,end=0;
            foreach(i;-radius..size+radius){
                int u=borderIndex(i,size,mode);
                T v=u<0?outside:(axis?tmp[u,line,k]:src[line,u,k]);
                while(end>first && positions[first]<i-2*radius)first++;
                while(end>first && (high?values[end-1]<=v:values[end-1]>=v))end--;
                positions[end]=i;values[end++]=v;
                if(i>=radius){
                    if(axis)dst[i-radius,line,k]=values[first];
                    else tmp[line,i-radius,k]=values[first];
                }
            }
        }
    }
    return dst;
}

Mat!T morphology(T)(const Mat!T src,Morphology operation,int rx=1,int ry=1,
                    Border mode=Border.replicate,T outside=0){
    enforce(rx>=0 && ry>=0 && rx<=65535 && ry<=65535 &&
            src.width<=int.max-2*rx && src.height<=int.max-2*ry);
    bool high=operation==Morphology.dilate || operation==Morphology.close;
    auto a=extrema(src,rx,ry,high,mode,outside);
    final switch(operation){
        case Morphology.erode:
        case Morphology.dilate:return a;
        case Morphology.open:
        case Morphology.close:return extrema(a,rx,ry,!high,mode,outside);
        case Morphology.gradient:return absDiff(a,extrema(src,rx,ry,true,mode,outside));
    }
}

unittest {
    import std.exception : assertThrown;
    assert(borderIndex(-1,5,Border.reflect101)==1);
    assert(borderIndex(-1,5,Border.reflect)==0);
    assert(borderIndex(-9,5,Border.wrap)==1);
    assert(borderIndex(-5,1,Border.constant)==-1);
    assert(borderIndex(99,1,Border.reflect101)==0);
    auto rgb=Mat8(3,1,3);
    rgb.pixels[]=[255,0,0,0,255,0,0,0,255];
    auto gray=rgb.cvtColor(ColorConversion.rgbToGray);
    assert(gray.pixels==[76,150,29]);
    assert(gray.binaryMask(100).pixels==[0,255,0]);
    assert(gray.equalizeHist.pixels==[128,255,0]);
    assert(rgb.cvtColor(ColorConversion.addAlpha)[0,1,3]==255);
    assert(gray.convertTo!float.cvtColor(ColorConversion.grayToRGBA)[0,0,3]==1);
    assert(gray.sobel[0,1]==-188);
    assert(gray.boxBlur(1,0,Border.replicate).pixels==[101,85,69]);
    assert(gray.morphology(Morphology.dilate).pixels==[150,150,150]);
    assert(gray.morphology(Morphology.erode).pixels==[76,29,29]);
    assert(gray.morphology(Morphology.gradient).pixels==[74,121,121]);
    assert(gray.morphology(Morphology.open,5,2).pixels==[29,29,29]);
    assert(gray.addWeighted(1.0,gray,1.0).pixels==[152,255,58]);
    immutable double[3] d=[-1,0,1];
    assert(filter2D!short(gray,d[],3)[0,1]==-47);
    auto single=Mat16(1,1,4);
    single.fill(60000);
    assert(single.gaussianBlur(4,1).pixels==single.pixels);
    assert(single.boxBlur(2,3).pixels==single.pixels);
    assertThrown(gray.gaussianBlur(2,0));
}

// Sort each vertical triple once. The median of nine is the median of
// max(lows), median(middles), min(highs) across the three columns.
private ubyte middle(ubyte a,ubyte b,ubyte c) pure nothrow @nogc {
    pragma(inline,true);
    ubyte lo=a<b?a:b,hi=a>b?a:b;
    return c<lo?lo:c>hi?hi:c;
}

private Mat8 median3(const Mat8 src,Border mode){
    int w=src.width,h=src.height,c=src.channels,n=w*c;
    auto dst=Mat8(w,h,c);
    auto lo=new ubyte[size_t(n)+2*c],mid=lo.dup,hi=lo.dup;
    auto zero=new ubyte[n];
    foreach(y;0..h){
        int top=borderIndex(y-1,h,mode),bottom=borderIndex(y+1,h,mode);
        auto a=top<0?zero:src.row(top),b=src.row(y),d=bottom<0?zero:src.row(bottom);
        foreach(i;0..n){
            size_t j=size_t(i)+c;
            lo[j]=min(a[i],b[i],d[i]);
            hi[j]=max(a[i],b[i],d[i]);
            mid[j]=middle(a[i],b[i],d[i]);
        }
        foreach(edge;[-1,w]){
            int u=borderIndex(edge,w,mode);
            foreach(k;0..c){
                size_t j=(long(edge)+1)*c+k;
                if(u<0)lo[j]=mid[j]=hi[j]=0;
                else{
                    size_t p=(size_t(u)+1)*c+k;
                    lo[j]=lo[p];mid[j]=mid[p];hi[j]=hi[p];
                }
            }
        }
        auto outRow=dst.row(y);
        foreach(i,ref v;outRow){
            auto j=i+c,k=j+c;
            v=middle(max(lo[i],lo[j],lo[k]),middle(mid[i],mid[j],mid[k]),min(hi[i],hi[j],hi[k]));
        }
    }
    return dst;
}

/// Sliding byte histogram, per channel, replicated edges by default.
Mat8 medianBlur(const Mat8 src,int radius,Border mode=Border.replicate){
    enforce(radius>=0 && radius<=1023);
    if(!radius)return src.clone();
    if(radius==1)return median3(src,mode);
    int w=src.width,h=src.height,c=src.channels;
    auto dst=Mat8(w,h,c);
    int rank=(2*radius+1)^^2/2;
    foreach(y;0..h)foreach(k;0..c){
        int[256] hist;
        void column(long x,int change){
            int u=borderIndex(x,w,mode);
            foreach(j;-radius..radius+1){
                int v=borderIndex(long(y)+j,h,mode);
                hist[u<0||v<0?0:src[v,u,k]]+=change;
            }
        }
        foreach(i;-radius..radius+1)column(i,1);
        auto b=dst.row(y);
        foreach(x;0..w){
            int sum;
            foreach(i,n;hist)if((sum+=n)>rank){b[x*c+k]=cast(ubyte)i;break;}
            if(x+1<w){
                column(long(x)-radius,-1);
                column(long(x)+radius+1,1);
            }
        }
    }
    return dst;
}

/// Compare to the rounded local mean minus an offset.
Mat8 adaptiveMeanThreshold(const Mat8 src,int radius,double offset=0,bool inverse=false){
    enforce(src.channels==1 && radius>0 && isFinite(offset));
    auto dst=src.boxBlur(radius,radius,Border.replicate);
    foreach(y;0..src.height){
        auto a=src.row(y);
        foreach(i,ref p;dst.row(y))p=((a[i]>p-offset)!=inverse)?255:0;
    }
    return dst;
}

/// 3x3 Sobel, L2 magnitude, four-direction suppression and 8-neighbor hysteresis.
/// Apply gaussianBlur explicitly when smoothing is wanted.
Mat8 canny(const Mat8 src,double low,double high){
    int w=src.width,h=src.height;
    enforce(src.channels==1 && low>=0 && high>=low && isFinite(high) && w<=int.max/h);
    auto gx=src.sobel(false,Border.replicate),gy=src.sobel(true,Border.replicate);
    auto dst=Mat8(w,h);
    auto tags=dst.pixels;
    auto values=gx.pixels;
    auto vertical=gy.pixels;
    auto dirs=new int[w*h];
    foreach(i,ref v;values){
        float u=vertical[i];
        auto ax=abs(v),ay=abs(u);
        dirs[i]=ay<ax*0.41421356237?0:ay>ax*2.41421356237?1:v*u<0?2:3;
        v=v*v+u*u;
    }
    int[] queue;
    float at(int x,int y){
        return x<0||x>=w||y<0||y>=h?0:values[y*w+x];
    }
    foreach(y;0..h)foreach(x;0..w){
        int i=y*w+x,dir=dirs[i];
        auto v=values[i];
        if(v<=low*low)continue;
        int dx=dir==1?0:dir==2?-1:1,dy=dir==0?0:1;
        auto right=at(x+dx,y+dy);
        if(v<=at(x-dx,y-dy)||v<right||(dir>=2 && v==right))continue;
        if(v>high*high){tags[i]=255;queue~=i;}
        else tags[i]=1;
    }
    for(size_t j=0;j<queue.length;j++){
        int x=queue[j]%w,y=queue[j]/w;
        foreach(v;max(0,y-1)..min(h-1,y+1)+1)foreach(u;max(0,x-1)..min(w-1,x+1)+1){
            int i=v*w+u;
            if(tags[i]==1){tags[i]=255;queue~=i;}
        }
    }
    foreach(ref p;tags)if(p!=255)p=0;
    return dst;
}

unittest {
    auto a=Mat8(9,7);
    a[3,4]=255;
    assert(a.medianBlur(1).histogram()[0]==63);
    assert(a.adaptiveMeanThreshold(1).histogram()[255]==1);
    a.roi(4,0,5,7).fill(255);
    auto edges=a.canny(30,80);
    assert(edges.histogram()[255]==7);
    foreach(y;0..7)assert(edges[y,3]==255);
    assert(a.canny(1500,2000).histogram()[255]==0);
}

unittest {
    // Compare optimized paths with direct neighborhoods on padded, tiny images.
    import std.algorithm : sort;
    uint seed=91;
    foreach(w;[1,2,5,12])foreach(h;[1,3,7])foreach(c;1..5){
        auto src=Mat8(w+4,h+1,c).roi(1,1,w,h);
        foreach(y;0..h)foreach(ref p;src.row(y)){
            seed=seed*1664525+1013904223;p=cast(ubyte)(seed>>24);
        }
        foreach(mode;[Border.constant,Border.replicate,Border.reflect,Border.reflect101,Border.wrap]){
            auto med=src.medianBlur(1,mode);
            auto er=src.morphology(Morphology.erode,1,1,mode);
            auto di=src.morphology(Morphology.dilate,1,1,mode);
            auto box=src.boxBlur(1,1,mode);
            foreach(y;0..h)foreach(x;0..w)foreach(k;0..c){
                ubyte[9] window;
                int sum;
                foreach(j;0..9){
                    int v=borderIndex(y+j/3-1,h,mode),u=borderIndex(x+j%3-1,w,mode);
                    window[j]=u<0||v<0?0:src[v,u,k];sum+=window[j];
                }
                sort(window[]);
                assert(med[y,x,k]==window[4] && di[y,x,k]==window[8] && er[y,x,k]==window[0]);
                assert(box[y,x,k]==(sum+4)/9);
            }
            double[] weights=[0.125,0.25,0.25,0.25,0.125];
            auto kernel=new double[25];
            foreach(i,ref value;kernel)value=weights[i/5]*weights[i%5];
            FilterWorkspace workspace;
            auto dst=src.clone();
            workspace.separableInto(dst,dst,weights,weights,mode);
            assert(dst.pixels==filter2D!ubyte(src,kernel,5,mode).pixels);
        }
    }
}

unittest {
    import std.meta : AliasSeq;
    foreach(T;AliasSeq!(ubyte,ushort,short,int,float,double)){
        auto m=Mat!T(3,3,4);
        m.fill(5);
        auto a=m.cvtColor(ColorConversion.swapRB);
        assert(a[0,1,2]==5);
        auto parts=a.splitChannels;
        assert(mergeChannels(parts).pixels==m.pixels);
        assert(m.morphology(Morphology.close)[0,1,1]==5);
        assert(m.boxBlur(1,2)[1,0]==5);
        assert(m.gaussianBlur(2,1)[0,0]==5);
        assert(m.absDiff(a)[0,0]==0);
    }
}
