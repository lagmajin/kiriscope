module kiriscope.studiofx;

import std.algorithm : min, max, clamp;
import std.math : abs, ceil, isFinite, cos, sin, atan2, sqrt;
import core.stdc.math : pow;
import std.exception : enforce;
import kiriscope.studio : MaskPoint;

private int rows(size_t n,int w){
    enforce(w>0 && n && n<=int.max && n%w==0);
    return cast(int)(n/w);
}

/// In-place normalized coverage. Scratch storage belongs to one caller.
struct RotoFilter {
    private float[] tmp;
    void apply(float[] a,int w,float feather,float expansion,float opacity=1){
        int h=rows(a.length,w);
        enforce(isFinite(feather)&&isFinite(expansion)&&opacity>=0&&opacity<=1);
        if(tmp.length<a.length) tmp.length=a.length;
        if(feather>0.5f){
            int r=cast(int)ceil(min(feather,64f));
            foreach(y;0..h){
                auto line=a[y*w..(y+1)*w];
                double sum=0;
                foreach(i;-r..r+1) sum+=line[clamp(i,0,w-1)];
                foreach(x;0..w){
                    tmp[y*w+x]=cast(float)(sum/(2*r+1));
                    sum+=cast(double)line[x+min(r+1,w-1-x)]-line[max(0,x-r)];
                }
            }
            foreach(x;0..w){
                double sum=0;
                foreach(i;-r..r+1) sum+=tmp[clamp(i,0,h-1)*w+x];
                foreach(y;0..h){
                    a[y*w+x]=cast(float)(sum/(2*r+1));
                    sum+=cast(double)tmp[(y+min(r+1,h-1-y))*w+x]-tmp[max(0,y-r)*w+x];
                }
            }
        }
        if(abs(expansion)>0.5f){
            int r=cast(int)ceil(min(abs(expansion),64f));
            if(expansion>0) morph!max(a,w,h,r);
            else morph!min(a,w,h,r);
        }
        if(opacity<1) a[]*=opacity;
    }
    private void morph(alias op)(float[] a,int w,int h,int r){
        foreach(y;0..h) foreach(x;0..w){
            float v=a[y*w+x];
            foreach(i;max(0,x-r)..x+min(w-x,r+1)) v=op(v,a[y*w+i]);
            tmp[y*w+x]=v;
        }
        foreach(y;0..h){
            auto line=a[y*w..(y+1)*w];
            line[]=tmp[y*w..(y+1)*w];
            foreach(i;max(0,y-r)..y+min(h-y,r+1))
                foreach(x;0..w) line[x]=op(line[x],tmp[i*w+x]);
        }
    }
}

struct PlanePoint { float x=0,y=0; }
struct PlaneResult {
    double[9] matrix;
    PlanePoint[4] corners;
    int inliers;
    double confidence=0;
    bool valid;
}
/// Optional C ABI backend. Flow fills up to capacity pairs, fit fills row-major H.
struct PlaneBackend {
    extern(C) int function(const(ubyte)*,const(ubyte)*,int,int,PlanePoint*,PlanePoint*,ubyte*,float*,int) flow;
    extern(C) int function(PlanePoint*,PlanePoint*,int,double,double*) fit;
}

PlaneResult trackPlane(PlaneBackend cv,const(ubyte)[] prev,const(ubyte)[] next,int w,
                       PlanePoint[4] corners,double tolerance=3){
    int h=rows(prev.length,w);
    enforce(prev.length==next.length && cv.flow && cv.fit);
    PlaneResult result;
    if(!(tolerance>0 && isFinite(tolerance))) return result;
    foreach(p;corners) if(!isFinite(p.x)||!isFinite(p.y)) return result;
    PlanePoint[500] a,b;
    ubyte[500] ok;
    float[500] err;
    int n=cv.flow(prev.ptr,next.ptr,w,h,a.ptr,b.ptr,ok.ptr,err.ptr,500);
    if(n<4||n>500) return result;
    int k=0;
    foreach(i;0..n){
        if(!ok[i]||!isFinite(b[i].x)||!isFinite(b[i].y)||!isFinite(err[i])||err[i]>4*tolerance) continue;
        a[k]=a[i]; b[k++]=b[i];
    }
    if(k<4) return result;
    auto m=result.matrix[];
    int count=cv.fit(a.ptr,b.ptr,k,tolerance,m.ptr);
    if(count<0||count>k) return result;
    foreach(v;m) if(!isFinite(v)) return result;
    foreach(i,p;corners){
        double z=m[6]*p.x+m[7]*p.y+m[8];
        if(abs(z)<=float.epsilon) continue; // OpenCV maps these points to the origin
        auto x=cast(float)((m[0]*p.x+m[1]*p.y+m[2])*(1/z));
        auto y=cast(float)((m[3]*p.x+m[4]*p.y+m[5])*(1/z));
        if(!isFinite(x)||!isFinite(y)) return PlaneResult.init;
        result.corners[i]=PlanePoint(x,y);
    }
    result.inliers=count;
    result.confidence=cast(double)count/k;
    result.valid=count>=4 && result.confidence>=0.15;
    return result;
}

struct CameraMotion { double x=0,y=0,rotation=0,scale=1; }

CameraMotion estimateCamera(const(MaskPoint)[] a,const(MaskPoint)[] b,bool rotate=true,bool zoom=true){
    auto n=min(a.length,b.length);
    if(n<4) return CameraMotion.init;
    double ax=0,ay=0,bx=0,by=0;
    foreach(i;0..n){
        ax+=a[i].x; ay+=a[i].y; bx+=b[i].x; by+=b[i].y;
    }
    ax/=n; ay/=n; bx/=n; by/=n;
    double dot=0,cross=0,mag=0;
    foreach(i;0..n){
        double x=a[i].x-ax,y=a[i].y-ay,u=b[i].x-bx,v=b[i].y-by;
        dot+=x*u+y*v; cross+=x*v-y*u; mag+=x*x+y*y;
    }
    double angle=rotate&&mag>1e-9?atan2(cross,dot):0;
    double s=zoom&&mag>1e-9?max(1e-6,sqrt(dot*dot+cross*cross)/mag):1;
    double c=cos(angle),t=sin(angle);
    return CameraMotion(bx-s*(c*ax-t*ay),by-s*(t*ax+c*ay),angle,s);
}

/// legacyScale reproduces ArtifactCore's extra unit in the scale sum.
void smoothCamera(const(CameraMotion)[] src,CameraMotion[] dst,int window,bool legacyScale=true){
    enforce(window>0 && src.length==dst.length && src.ptr!=dst.ptr);
    auto r=window/2;
    foreach(i,ref v;dst){
        auto lo=i>r?i-r:0, hi=i+min(src.length-i,r+1);
        double x=0,y=0,a=0,s=legacyScale?1:0;
        foreach(p;src[lo..hi]){
            x+=p.x; y+=p.y; a+=p.rotation; s+=p.scale;
        }
        double n=hi-lo;
        v=CameraMotion(x/n,y/n,a/n,s/n);
    }
}

/// Packed RGB32, nearest sampling, replicated edges, separate output.
void stabilizeRGB32(const(uint)[] src,int w,uint[] dst,int dw,CameraMotion m){
    int h=rows(src.length,w),dh=rows(dst.length,dw);
    enforce(src.ptr!=dst.ptr && m.scale>0 && isFinite(m.scale) && isFinite(m.rotation)
            && isFinite(m.x) && isFinite(m.y));
    double c=cos(-m.rotation),s=sin(-m.rotation);
    float a=cast(float)(1/m.scale*c),b=cast(float)(1/m.scale*s);
    float tx=cast(float)(-(m.x*c-m.y*s)/m.scale),ty=cast(float)(-(m.x*s+m.y*c)/m.scale);
    enforce(isFinite(a)&&isFinite(b)&&isFinite(tx)&&isFinite(ty));
    foreach(y;0..dh){
        float v=y-dh*0.5f;
        foreach(x;0..dw){
            float u=x-dw*0.5f;
            float px=a*u-b*v+tx+w*0.5f,py=b*u+a*v+ty+h*0.5f;
            int ix=px>=w?w-1:px>0?cast(int)px:0;
            int iy=py>=h?h-1:py>0?cast(int)py:0;
            dst[y*dw+x]=src[iy*w+ix];
        }
    }
}

struct StudioLevels {
    double black=0,white=255,gamma=1,outBlack=0,outWhite=255;
    void apply(const(float)[] src,float[] dst) const {
        enforce(src.length==dst.length && src.length%4==0 && white>black && gamma>0);
        double exponent=1.0/gamma;
        foreach(i;0..src.length/4){
            static foreach(j;0..3){{
                double v=clamp((src[4*i+j]*255.0-black)/(white-black),0.0,1.0);
                dst[4*i+j]=cast(float)((pow(v,exponent)*(outWhite-outBlack)+outBlack)/255.0);
            }}
            dst[4*i+3]=src[4*i+3];
        }
    }
}

enum StudioBlend { normal, add, subtract, multiply, screen, overlay, darken, lighten,
                   dodge, burn, hardLight, softLight, difference, exclusion, linearBurn,
                   divide,pinLight,vividLight,linearLight,hardMix,classicBurn,linearDodge,
                   classicDodge,classicDifference,hue,saturation,color,luminosity,dissolve,
                   dancingDissolve,stencilAlpha,stencilLuma,silhouetteAlpha,silhouetteLuma }

private float channel(StudioBlend mode)(float b,float f){
    with(StudioBlend) final switch(mode){
        case normal: return f;
        case add: return min(b+f,1f);
        case subtract: return max(b-f,0f);
        case multiply: return b*f;
        case screen: return 1-(1-b)*(1-f);
        case overlay: return b<0.5f?2*b*f:1-2*(1-b)*(1-f);
        case darken: return min(b,f);
        case lighten: return max(b,f);
        case dodge: return f==1?1:min(1f,b/(1-f));
        case burn: return f==0?0:max(0f,1-(1-b)/f);
        case hardLight: return f<0.5f?2*f*b:1-2*(1-f)*(1-b);
        case softLight:
            if(f<0.5f) return b-(1-2*f)*b*(1-b);
            float d=b<=0.25f?((16*b-12)*b+4)*b:sqrt(b);
            return b+(2*f-1)*(d-b);
        case difference: return abs(b-f);
        case exclusion: return b+f-2*b*f;
        case divide: return min(b/max(f,1e-6f),1f);
        case pinLight: return f<0.5f?min(b,2*f):max(b,2*(f-0.5f));
        case vividLight: return f<0.5f?(f==0?0:max(1-(1-b)/(2*f),0f)):
                                           (f==1?1:min(b/(2*(1-f)),1f));
        case linearLight: return clamp(b+2*f-1,0f,1f);
        case hardMix: return b+f>=1?1:0;
        case classicBurn: return f==0?0:max(0f,1-(1-b)/f);
        case classicDodge: return f==1?1:min(1f,b/(1-f));
        case linearDodge: return min(b+f,1f);
        case classicDifference: return abs(b-f);
        case hue: case saturation: case color: case luminosity:
        case stencilAlpha: case stencilLuma: case silhouetteAlpha: case silhouetteLuma:
            assert(0);
        case dissolve: case dancingDissolve: return f;
        case linearBurn: return max(b+f-1,0f);
    }
}

/// Straight RGBA. Like ColorBlendMode::blend, opacity already includes source alpha.
void studioComposite(const(float)[] base,const(float)[] top,float[] dst,StudioBlend mode,float opacity){
    enforce(base.length==top.length && base.length==dst.length && base.length%4==0);
    float s=clamp(opacity,0f,1f);
    if(s==0){if(dst.ptr!=base.ptr)dst[]=base[]; return;}
    final switch(mode){
        static foreach(m;__traits(allMembers,StudioBlend)){
            case __traits(getMember,StudioBlend,m):
                foreach(i;0..dst.length/4){
                    auto k=i*4;
                    enum op=__traits(getMember,StudioBlend,m);
                    static if(op>=StudioBlend.stencilAlpha){
                        float factor=s;
                        static if(op==StudioBlend.stencilLuma||op==StudioBlend.silhouetteLuma)
                            factor=unit(luma(top[k..k+3])*s);
                        static if(op>=StudioBlend.silhouetteAlpha) factor=1-factor;
                        if(dst.ptr!=base.ptr)dst[k..k+3]=base[k..k+3];
                        dst[k+3]=unit(base[k+3]*factor);
                    }else{
                    static if(op>=StudioBlend.hue&&op<=StudioBlend.luminosity){
                        auto x=toHSL(base[k..k+3]),y=toHSL(top[k..k+3]);
                        static if(op==StudioBlend.hue||op==StudioBlend.color) x.h=y.h;
                        static if(op==StudioBlend.saturation||op==StudioBlend.color) x.s=y.s;
                        static if(op==StudioBlend.luminosity) x.l=y.l;
                        x.h=x.h*360/360;
                        auto rgb=fromHSL(x);
                    }
                    float a=clamp(base[k+3],0f,1f), alpha=s+a*(1-s);
                    static foreach(j;0..3){{
                        float b=base[k+j],f=top[k+j];
                        static if(op>=StudioBlend.hue&&op<=StudioBlend.luminosity) float c=unit(rgb[j]);
                        else static if(op==StudioBlend.dissolve||op==StudioBlend.dancingDissolve) float c=f;
                        else float c=clamp(channel!(__traits(getMember,StudioBlend,m))(b,f),0f,1f);
                        float p=b*a*(1-s)+(c*a+f*(1-a))*s;
                        dst[k+j]=alpha<=1e-6f?0:clamp(p/alpha,0f,1f);
                    }}
                    dst[k+3]=alpha<=1e-6f?0:alpha;
                    }
                }
                return;
        }
    }
}

unittest {
    RotoFilter filter;
    float[] a=[0,1,0];
    filter.apply(a,3,0,1); assert(a==[1,1,1]);
    a[0]=0; filter.apply(a,3,0,-1); assert(a==[0,0,1]);
    filter.apply(a,3,1,0); assert(abs(a[1]-1f/3)<1e-6);
    CameraMotion[3] src,dst;
    smoothCamera(src,dst,3); assert(dst[0].scale==1.5);
    smoothCamera(src,dst,3,false); assert(dst[0].scale==1);
    uint[] im=[1,2,3,4], warped=new uint[4];
    stabilizeRGB32(im,2,warped,2,dst[0]); assert(im==warped);
    MaskPoint[] p=[MaskPoint(0,0),MaskPoint(1,0),MaskPoint(1,1),MaskPoint(0,1)];
    auto q=p.dup; foreach(ref v;q) v.x+=2;
    assert(estimateCamera(p,q).x==2);
    float[] col=[0.5f,0.5f,1,1], top=[1,0,0,0], outp=new float[4];
    StudioLevels.init.apply(col,outp); assert(col==outp);
    studioComposite(col,top,outp,StudioBlend.multiply,1);
    assert(outp==[0.5f,0,0,1]);
}


unittest {
    static extern(C) int flow(const(ubyte)* a,const(ubyte)* b,int w,int h,PlanePoint* p,
                              PlanePoint* q,ubyte* ok,float* err,int capacity){
        foreach(i;0..6){
            ok[i]=cast(ubyte)(i!=4);
            err[i]=i==5?13:0;
            p[i]=q[i]=PlanePoint(i%2,i/2);
        }
        return 6;
    }
    static extern(C) int fit(PlanePoint* p,PlanePoint* q,int n,double threshold,double* m){
        assert(n==4);
        m[0..9]=[1.,0.,3.,0.,1.,2.,0.,0.,1.];
        return 4;
    }
    PlaneBackend backend=PlaneBackend(&flow,&fit);
    PlanePoint[4] corners;
    ubyte[4] img;
    auto r=trackPlane(backend,img,img,2,corners);
    assert(r.valid && r.corners[0]==PlanePoint(3,2) && r.confidence==1);
    assert(!trackPlane(backend,img,img,2,corners,0).valid);
    corners[1].x=float.nan;
    assert(!trackPlane(backend,img,img,2,corners).valid);
    RotoFilter filter;
    float[] single=[0.5f];
    filter.apply(single,1,120,-80,0.5f);
    assert(single[0]==0.25f);
}

private float unit(float x){return clamp(x,0f,1f);}
private float luma(const(float)[] c){return 0.2126f*c[0]+0.7152f*c[1]+0.0722f*c[2];}

struct StudioCurve {
    const(MaskPoint)[] points;
    void validate() const {
        foreach(i,p;points) enforce(isFinite(p.x)&&isFinite(p.y)&&(!i||p.x>points[i-1].x));
    }
    double evaluate(double x) const {
        if(!points.length) return x;
        if(x<=points[0].x) return points[0].y;
        if(x>=points[$-1].x) return points[$-1].y;
        foreach(i;1..points.length){
            auto a=points[i-1],b=points[i];
            if(x<=b.x) return a.y+(x-a.x)/(b.x-a.x)*(b.y-a.y);
        }
        return x;
    }
    void apply(const(float)[] src,float[] dst,StudioCurve[3] channels=StudioCurve.init) const {
        enforce(src.length==dst.length && src.length%4==0);
        validate();
        foreach(c;channels)c.validate();
        foreach(i;0..src.length/4){
            static foreach(j;0..3)
                dst[4*i+j]=cast(float)evaluate(channels[j].evaluate(src[4*i+j]));
            dst[4*i+3]=src[4*i+3];
        }
    }
}

private struct StudioHSL {float h=0,s=0,l=0;}
private StudioHSL toHSL(const(float)[] c){
    float r=c[0],g=c[1],b=c[2],hi=max(r,g,b),lo=min(r,g,b),d=hi-lo,l=(hi+lo)/2;
    if(d==0)return StudioHSL(0,0,l);
    float h=hi==r?(g-b)/d+(g<b?6:0):hi==g?(b-r)/d+2:(r-g)/d+4;
    return StudioHSL(h/6,d/(l>0.5f?2-hi-lo:hi+lo),l);
}
private float[3] fromHSL(StudioHSL c){
    float l=c.l,s=c.s;
    if(!s)return [l,l,l];
    float q=l<0.5f?l*(1+s):l+s-l*s,p=2*l-q;
    float component(float t){
        if(t<0)t+=1;
        if(t>1)t-=1;
        if(t<1f/6)return p+(q-p)*6*t;
        if(t<0.5f)return q;
        if(t<2f/3)return p+(q-p)*(2f/3-t)*6;
        return p;
    }
    return [component(c.h+1f/3),component(c.h),component(c.h-1f/3)];
}

struct HueShift {
    double degrees=0,saturation=0,lightness=0;
    private void adjust(ref StudioHSL c) const {
        c.h+=cast(float)(degrees/360);
        if(c.h<0)c.h+=1;
        if(c.h>1)c.h-=1;
        c.s=unit(c.s*(1+cast(float)(saturation/100)));
        c.l=unit(c.l+cast(float)(lightness/100));
    }
    void apply(const(float)[] src,float[] dst,HueShift[6] bands=HueShift.init) const {
        enforce(src.length==dst.length && src.length%4==0 && abs(degrees)<=360);
        foreach(b;bands) enforce(abs(b.degrees)<=360);
        foreach(i;0..src.length/4){
            size_t k=4*i;
            auto c=toHSL(src[k..k+3]);
            adjust(c);
            int j=c.h<=30f/360||c.h>=330f/360?0:c.h<=90f/360?1:
                c.h<=150f/360?2:c.h<=210f/360?3:c.h<=270f/360?4:5;
            bands[j].adjust(c);
            dst[k..k+3]=fromHSL(c)[];
            dst[k+3]=src[k+3];
        }
    }
}

struct StudioWhite {
    float[3] gain=[1,1,1];
    float tint=0,brightness=1;
    static StudioWhite grayWorld(const(float)[] src){
        enforce(src.length && src.length%4==0);
        double[3] sum=0;
        double n=src.length/4;
        foreach(i;0..src.length/4)
            static foreach(j;0..3) sum[j]+=src[4*i+j];
        double g=max(0.001,sum[1]/n);
        return StudioWhite([cast(float)(g/max(sum[0]/n,0.001)),1f,cast(float)(g/max(sum[2]/n,0.001))]);
    }
    void apply(const(float)[] src,float[] dst) const {
        enforce(src.length==dst.length && src.length%4==0);
        foreach(i;0..src.length/4){
            static foreach(j;0..3)
                dst[4*i+j]=unit(src[4*i+j]*gain[j]*(1+(j==1?tint:-tint)*0.5f)*brightness);
            dst[4*i+3]=src[4*i+3];
        }
    }
}

struct StudioWheels {
    float[3] lift=0,gamma=1,gain=0;
    float saturation=1,contrast=1,brightness=0;
    void apply(const(float)[] src,float[] dst) const {
        import core.stdc.math : powf;
        enforce(src.length==dst.length && src.length%4==0);
        foreach(g;gamma) enforce(g>0);
        foreach(i;0..src.length/4){
            size_t k=i*4;
            float l=luma(src[k..k+3]),low=1-unit(l*2),high=unit((l-0.5f)*2);
            low*=low;high*=high;
            static foreach(j;0..3){{
                float v=src[k+j]+lift[j]*low;
                if(gamma[j]!=1)v=powf(unit(v),1/gamma[j]);
                v*=1+gain[j]*high;
                if(saturation!=1)v=l+(v-l)*saturation;
                if(contrast!=1)v=(v-0.5f)*contrast+0.5f;
                dst[k+j]=unit(v+brightness);
            }}
            dst[k+3]=src[k+3];
        }
    }
}





unittest {
    import std.exception : assertThrown;
    auto curve=StudioCurve([MaskPoint(0,0),MaskPoint(0.5,0.25),MaskPoint(1,1)]);
    float[] src=[1f,0.5f,0f,0.25f],dst=new float[4];
    curve.apply(src,dst);
    assert(dst==[1f,0.25f,0f,0.25f]);
    assertThrown(StudioCurve([MaskPoint(1,0),MaskPoint(1,1)]).apply(src,dst));
    HueShift[6] bands;
    bands[0]=HueShift(120,0,0);
    float[] red=[1f,0f,0f,1f];
    HueShift.init.apply(red,dst,bands);
    assert(dst[1]==1 && dst[0]<1e-6f && dst[2]<1e-6f);
    StudioWheels.init.apply(src,dst);
    assert(src==dst);
    StudioWhite.grayWorld(src).apply(src,dst);
    assert(dst==[0.5f,0.5f,0f,0.25f]);
    studioComposite(src,red,dst,StudioBlend.silhouetteAlpha,0.25f);
    assert(dst[3]==0.1875f && dst[0..3]==src[0..3]);
    studioComposite(src,red,dst,StudioBlend.stencilLuma,1);
    assert(dst[3]==0.2126f*0.25f);
    studioComposite(src,red,dst,StudioBlend.hardMix,1);
    assert(dst==red);
}

/// Fuse the top layer's white balance with straight-alpha compositing.
/// The effective opacity includes source alpha, as in studioComposite.
void gradeComposite(const(float)[] base,const(float)[] top,float[] dst,
                    StudioWhite white,StudioBlend mode,float opacity){
    enforce(base.length==top.length && base.length==dst.length && base.length%4==0 && isFinite(opacity));
    float s=unit(opacity);
    static foreach(m;[StudioBlend.normal,StudioBlend.multiply,StudioBlend.screen]){
        if(mode==m){
            if(s==0){if(dst.ptr!=base.ptr)dst[]=base[];return;}
            version(LDC) version(X86_64) {
                import core.simd : float4;
                import ldc.simd : loadUnaligned,storeUnaligned;
                import ldc.gccbuiltins_x86 : lo=__builtin_ia32_minps,hi=__builtin_ia32_maxps;
                float4 one=1,zero=0,gain=1,tint=1;
                static foreach(j;0..3){
                    gain.array[j]=white.gain[j];
                    tint.array[j]=1+(j==1?white.tint:-white.tint)*0.5f;
                }
                foreach(i;0..dst.length/4){
                    size_t k=i*4;
                    float a=unit(base[k+3]),alpha=s+a*(1-s);
                    auto b=loadUnaligned!float4(cast(const(float4)*)(base.ptr+k));
                    auto f=loadUnaligned!float4(cast(const(float4)*)(top.ptr+k));
                    f=lo(one,hi(zero,f*gain*tint*white.brightness));
                    static if(m==StudioBlend.normal)auto mixValue=f;
                    else static if(m==StudioBlend.multiply)auto mixValue=b*f;
                    else auto mixValue=one-(one-b)*(one-f);
                    auto value=b*a*(1-s)+(lo(one,hi(zero,mixValue))*a+f*(1-a))*s;
                    float4 rgba=zero;
                    if(alpha>1e-6f){
                        rgba=lo(one,hi(zero,value/alpha));
                        rgba.array[3]=alpha;
                    }
                    storeUnaligned!float4(rgba,dst.ptr+k);
                }
                return;
            }
            foreach(i;0..dst.length/4){
                auto k=4*i;
                float a=unit(base[k+3]),alpha=s+a*(1-s);
                static foreach(j;0..3){{
                    float b=base[k+j];
                    float f=unit(top[k+j]*white.gain[j]*(1+(j==1?white.tint:-white.tint)*0.5f)*white.brightness);
                    float value=b*a*(1-s)+(unit(channel!m(b,f))*a+f*(1-a))*s;
                    dst[k+j]=alpha<=1e-6f?0:unit(value/alpha);
                }}
                dst[k+3]=alpha<=1e-6f?0:alpha;
            }
            return;
        }
    }
    throw new Exception("Unsupported fused blend");
}

unittest {
    auto w=StudioWhite([1.1f,0.9f,1.2f],0.12f,1.2f);
    float[] base=[0.1f,0.2f,0.3f,0.4f],top=[1f,0.4f,0.9f,0.2f];
    auto a=base.dup,b=base.dup,tmp=base.dup;
    foreach(m;[StudioBlend.normal,StudioBlend.multiply,StudioBlend.screen]){
        w.apply(top,tmp);
        studioComposite(base,tmp,a,m,0.76f);
        gradeComposite(base,top,b,w,m,0.76f);
        assert(a==b);
    }
}
