import kiriscope;
import kiriscope.compute : Backend;
import kiriscope.portable;
import std.stdio,std.datetime.stopwatch,std.exception,std.math,std.algorithm;
extern(C) void* refBegin();
extern(C) void refEnd(void*);
extern(C) double refSpectrum(void*,int,int,int,float*,float*);
double median(double delegate() run){
    enforce(run()>=0);
    double[5] times;
    foreach(ref v;times){v=run();enforce(v>=0);}
    sort(times[]);return times[2];
}
void main(){
    enum w=3840,h=2160,n=w*h;
    auto cv=refBegin();enforce(cv !is null);scope(exit)refEnd(cv);
    auto src=new float[n*2],gold=new float[n*2];
    uint seed=1;
    foreach(i;0..n){
        seed=seed*1664525+1013904223;
        src[i*2]=(seed>>8)/16777216.0f;src[i*2+1]=0;
    }
    auto us=median({return refSpectrum(cv,w,h,0,src.ptr,gold.ptr);});
    writeln("backend,transpose,us,max_cv,rmse_cv,max_roundtrip");
    writefln("opencv_cuda,,%.1f,0,0,",us);
    foreach(b;[Backend.vulkan,Backend.directX12]){
        auto g=new PortableVision(b,b==Backend.vulkan?"build/kiri_vk.dll":"build/kiri_dx12.dll");
        scope(exit)g.close();
        auto z=src.dup;
        foreach(sharedMode;[false,true]){
            g.transposeColumns=sharedMode;
            us=median({
                z[]=src[];
                auto timer=StopWatch(AutoStart.yes);
                g.fft32InPlace(z,w,h);
                return timer.peek.total!"nsecs"/1000.;
            });
            double peak=0,sum=0,back=0;
            foreach(i,v;z){
                double a=v-gold[i];sum+=a*a;peak=max(peak,abs(a));
            }
            g.fft32InPlace(z,w,h,true);
            foreach(i,v;z){enforce(isFinite(v));back=max(back,abs(v-src[i]));};
            writefln("%s,%s,%.1f,%.9g,%.9g,%.9g",b,sharedMode,us,peak,sqrt(sum/(n*2)),back);
            enforce(isFinite(sum) && back<1e-4);
        }
    }
}
