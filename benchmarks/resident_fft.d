import kiriscope, kiriscope.portable;
import kiriscope.compute : Backend;
import std.stdio,std.algorithm,std.math,std.exception,std.datetime.stopwatch;
extern(C) void* refBegin();
extern(C) void refEnd(void*);
extern(C) double refResident(void*,int,int,float*,float*);
double peak(float[] a,float[] b){
    double err=0;
    foreach(i,v;a){
        enforce(isFinite(v));
        err=max(err,abs(v-b[i]));
    }
    enforce(err<0.0001);
    return err;
}
void main(){
    auto cv=refBegin();enforce(cv !is null);scope(exit)refEnd(cv);
    writeln("width,height,backend,mode,us_per_pair,max_src,max_cv");
    foreach(shape;[[640,360],[3840,2160]]){
        int w=shape[0],h=shape[1];
        uint seed=1;
        auto input=new float[2*w*h],z=input.dup,gold=input.dup;
        foreach(ref v;input){seed=seed*1664525+1013904223;v=(seed>>8)/16777216.0f;}
        double[5] times;
        foreach(ref t;times){
            t=refResident(cv,w,h,input.ptr,gold.ptr);
            enforce(t>=0);
        }
        sort(times[]);
        writefln("%s,%s,opencv_cuda,resident,%.2f,%.9g,0",w,h,times[2]/4,peak(gold,input));
        static foreach(b;[Backend.cuda,Backend.vulkan,Backend.directX12]){{
            static if(b==Backend.cuda)auto g=new CudaVision("build/kiri_accel.dll");
            else auto g=new PortableVision(b,b==Backend.vulkan?"build/kiri_vk.dll":"build/kiri_dx12.dll");
            scope(exit)g.close();
            foreach(mode;["per_transform","resident","once"]){
                foreach(k;0..6){
                    z[]=input[];
                    if(mode=="resident")g.stageSpectrum(z,w,h);
                    auto timer=StopWatch(AutoStart.yes);
                    if(mode=="once")g.stageSpectrum(z,w,h);
                    foreach(j;0..4){
                        if(mode=="per_transform"){g.fft32InPlace(z,w,h);g.fft32InPlace(z,w,h,true);}
                        else{g.residentFFT();g.residentFFT(true);}
                    }
                    if(mode=="once")g.readSpectrum(z);
                    if(k)times[k-1]=timer.peek.total!"nsecs"/1000.;
                    if(mode=="resident")g.readSpectrum(z);
                }
                sort(times[]);
                writefln("%s,%s,%s,%s,%.2f,%.9g,%.9g",w,h,b,mode,times[2]/4,peak(z,input),peak(z,gold));
            }
        }}
    }
}
