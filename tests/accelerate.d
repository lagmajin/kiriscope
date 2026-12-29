import kiriscope;
import std.math : abs;
import std.exception : enforce;
import std.stdio;

void main(){
    auto gpu=new CudaVision("build/kiri_accel.dll");
    scope(exit)gpu.close();
    foreach(w;[1,2,5,15,64,127,180,320]){
        int h=w==1?1:37;
        auto a=Mat64f(w,h);
        auto z=new SpectrumValue[w*h];
        foreach(i,ref p;a.pixels){p=double(i%19)/19;z[i]=SpectrumValue(p,p/3);}
        auto cpu=a.dct2(),dev=gpu.dct2(a),back=gpu.dct2(dev,true);
        auto f=z.dup,g=z.dup;
        fft2InPlace(f,w,h);
        gpu.fft2InPlace(g,w,h);
        foreach(i,p;g)enforce(abs(p.re-f[i].re)+abs(p.im-f[i].im)<1e-8);
        gpu.fft2InPlace(g,w,h,true);
        auto base=cpu.pixels,rt=back.pixels,src=a.pixels;
        foreach(i,p;dev.pixels){
            enforce(abs(p-base[i])<1e-9 && abs(rt[i]-src[i])<1e-9);
            enforce(abs(g[i].re-z[i].re)+abs(g[i].im-z[i].im)<1e-9);
        }
    }
    auto a=Mat8(323,193).roi(1,1,319,189);
    uint r=56;
    foreach(y;0..a.height)foreach(ref v;a.row(y)){r=1664525*r+1013904223;v=cast(ubyte)(r>>24);}
    auto p=detectOrb(a),q=gpu.detectOrb(a);
    enforce(p.length==q.length && p.length>100);
    int diff;
    foreach(i,x;p){
        enforce(x.x==q[i].x && x.y==q[i].y && x.score==q[i].score);
        if(x.bits!=q[i].bits)diff++;
    }
    writeln("different descriptors ",diff,"/",p.length);
    enforce(diff<=2);
    foreach(mutual;[false,true])
        enforce(matchOrb(p,q,mutual)==gpu.matchOrb(p,q,mutual));
    writeln("accelerator passed");
}
