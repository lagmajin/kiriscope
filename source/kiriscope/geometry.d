module kiriscope.geometry;
import kiriscope.mat;
import std.exception : enforce;
import std.algorithm : min, max;
import std.math : isFinite, floor, abs;

import kiriscope.imgproc : Border,borderIndex;

enum Interpolation { nearest, linear }

private T sample(T)(const Mat!T src,long x,long y,int c,Border mode,T outside){
    int u=borderIndex(x,src.width,mode),v=borderIndex(y,src.height,mode);
    return u<0||v<0?outside:src[v,u,c];
}

private void interpolate(T)(const Mat!T src,T[] dst,double x,double y,
                           Interpolation method,Border mode,T outside){
    if(!(abs(x)<4e18 && abs(y)<4e18)){dst[]=outside;return;}
    if(method==Interpolation.nearest){
        long u=cast(long)floor(x+0.5),v=cast(long)floor(y+0.5);
        foreach(k,ref p;dst)p=sample(src,u,v,cast(int)k,mode,outside);
        return;
    }
    enforce(method==Interpolation.linear);
    long u=cast(long)floor(x),v=cast(long)floor(y);
    double a=x-u,b=y-v;
    if(u>=0 && v>=0 && u+1<src.width && v+1<src.height){
        auto top=src.row(cast(int)v),bottom=src.row(cast(int)v+1);
        int base=cast(int)u*src.channels;
        foreach(k,ref p;dst){
            auto i=base+k,j=i+src.channels;
            p=pixelCast!T((1-b)*((1-a)*top[i]+a*top[j])+b*((1-a)*bottom[i]+a*bottom[j]));
        }
        return;
    }
    foreach(k,ref p;dst){
        int c=cast(int)k;
        double top=(1-a)*sample(src,u,v,c,mode,outside)+a*sample(src,u+1,v,c,mode,outside);
        double bottom=(1-a)*sample(src,u,v+1,c,mode,outside)+a*sample(src,u+1,v+1,c,mode,outside);
        p=pixelCast!T((1-b)*top+b*bottom);
    }
}

/// Nearest uses the upper-left grid. Linear uses half-pixel centers.
Mat!T resize(T)(const Mat!T src,int w,int h,Interpolation method=Interpolation.linear){
    enforce(!src.empty && method<=Interpolation.linear);
    int c=src.channels;
    auto dst=Mat!T(w,h,c);
    if(method==Interpolation.nearest){
        foreach(y;0..h){
            auto a=src.row(cast(int)(long(y)*src.height/h)),b=dst.row(y);
            foreach(x;0..w){
                int j=cast(int)(long(x)*src.width/w)*c;
                foreach(k;0..c)b[x*c+k]=a[j+k];
            }
        }
        return dst;
    }
    struct Axis {int lo,hi;double t;}
    static Axis coord(int i,int from,int to){
        double v=max(0.0,(double(i)+0.5)*from/to-0.5);
        int lo=cast(int)v;
        return Axis(lo,min(lo+1,from-1),v-lo);
    }
    auto cols=new Axis[w];
    foreach(x;0..w)cols[x]=coord(x,src.width,w);
    foreach(y;0..h){
        auto v=coord(y,src.height,h);
        auto a=src.row(v.lo),b=src.row(v.hi),outRow=dst.row(y);
        foreach(x,u;cols)foreach(k;0..c){
            int i=u.lo*c+k,j=u.hi*c+k;
            outRow[x*c+k]=pixelCast!T((1-v.t)*((1-u.t)*a[i]+u.t*a[j])+
                                     v.t*((1-u.t)*b[i]+u.t*b[j]));
        }
    }
    return dst;
}

/// Map contains source x,y coordinates for every output pixel.
Mat!T remap(T)(const Mat!T src,const Mat32f map,Interpolation method=Interpolation.linear,
               Border mode=Border.constant,T outside=0){
    enforce(!src.empty && map.channels==2);
    auto dst=Mat!T(map.width,map.height,src.channels);
    foreach(y;0..map.height){
        auto b=dst.row(y),coords=map.row(y);
        foreach(x;0..map.width){
            int i=x*src.channels;
            interpolate(src,b[i..i+src.channels],coords[2*x],coords[2*x+1],method,mode,outside);
        }
    }
    return dst;
}

private double[9] invert(double[9] m){
    double[9] a=[m[4]*m[8]-m[5]*m[7],m[2]*m[7]-m[1]*m[8],m[1]*m[5]-m[2]*m[4],
                 m[5]*m[6]-m[3]*m[8],m[0]*m[8]-m[2]*m[6],m[2]*m[3]-m[0]*m[5],
                 m[3]*m[7]-m[4]*m[6],m[1]*m[6]-m[0]*m[7],m[0]*m[4]-m[1]*m[3]];
    double det=m[0]*a[0]+m[1]*a[3]+m[2]*a[6];
    enforce(isFinite(det) && det!=0,"Singular transform");
    foreach(ref v;a){v/=det;enforce(isFinite(v));}
    return a;
}

/// Row-major source-to-destination matrix. Output pixel centers are at integers.
Mat!T warpPerspective(T)(const Mat!T src,double[9] matrix,int w,int h,
        Interpolation method=Interpolation.linear,Border mode=Border.constant,T outside=0){
    auto a=invert(matrix);
    int c=src.channels;
    auto dst=Mat!T(w,h,c);
    foreach(y;0..h){
        auto row=dst.row(y);
        foreach(x;0..w){
            double z=a[6]*x+a[7]*y+a[8];
            auto pixel=row[x*c..x*c+c];
            if(z==0){pixel[]=outside;continue;}
            interpolate(src,pixel,(a[0]*x+a[1]*y+a[2])/z,(a[3]*x+a[4]*y+a[5])/z,method,mode,outside);
        }
    }
    return dst;
}

Mat!T warpAffine(T)(const Mat!T src,double[6] m,int w,int h,
        Interpolation method=Interpolation.linear,Border mode=Border.constant,T outside=0){
    double[9] p=[m[0],m[1],m[2],m[3],m[4],m[5],0,0,1];
    return warpPerspective(src,p,w,h,method,mode,outside);
}

unittest {
    import std.exception : assertThrown;
    auto a=Mat8(2,2);
    a.pixels[]=[0,10,20,30];
    assert(a.resize(1,1)[0,0]==15);
    assert(a.resize(3,3,Interpolation.nearest)[2,1]==20);
    double[6] shift=[1,0,1,0,1,0];
    assert(a.warpAffine(shift,2,2).pixels==[0,0,0,20]);
    assert(a.warpAffine(shift,2,2,Interpolation.nearest,Border.wrap).pixels==[10,0,30,20]);
    auto map=Mat32f(2,1,2);
    map.pixels[]=[0.5f,0.5f,-1f,0f];
    assert(a.remap(map).pixels==[15,0]);
    double[9] singular=0;
    assertThrown(a.warpPerspective(singular,1,1));
}
