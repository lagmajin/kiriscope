import std.conv : to;
import kiriscope.compute;
import std.algorithm;
import std.math;
import std.datetime.stopwatch;
import std.stdio;
import std.exception;
import std.file : read;

extern(C) int configure(int,const(ubyte)*,int);
version(CVcuda) {
    extern(C) long compareCuda(int,int,int,ubyte*,ubyte*,int);
    extern(C) void closeCuda();
}
else extern(C) void compareFrame(int,int,int,int,ubyte*,ubyte*,int);

struct Timing {
    long[] samples;
    void add(long ns) { samples ~= ns; }
    void print() {
        samples.sort;
        writef(",%.3f,%.3f",samples[$/2]/1e6,samples[($*95)/100]/1e6);
    }
}
void main(string[] args) {
    enforce(args.length==3 || args.length==4,"video input.rgb library [backend]");
    auto ctx=Context.open(args.length>3?args[3].to!Backend:Backend.cuda,args[2]);
    scope(exit) ctx.close();
    enum w=1080,h=1920,n=w*h;
    auto raw=cast(ubyte[])read(args[1]);
    enforce(raw.length==60*n*3);
    auto a=ColorCurve.identity(), b=a, d=a, composed=a;
    foreach(k;0..3) foreach(i;0..256) {
        a.map[k][i]=cast(ubyte)min(255,i+7*k);
        b.map[k][i]=cast(ubyte)(255-i);
        d.map[k][i]=cast(ubyte)clamp(2*i-90,0,255);
    }
    foreach(k;0..3) foreach(i;0..256) {
        composed.map[k][i]=d.map[k][b.map[k][a.map[k][i]]];
    }
    version(CVcuda) writeln("channels,mode,cv_cuda_ms,cv_cuda_p95,cv_total_ms,cv_total_p95,kiri_ms,kiri_p95,kiri_total_ms,kiri_total_p95,mae,max,alpha_mae,alpha_max");
    else writeln("channels,mode,threads,opencv_ms,p95,gpu_resident_ms,p95,gpu_total_ms,p95,mae,max,alpha_mae,alpha_max");
    foreach(c;[3,4]) {
        auto src=new ubyte[n*c],cpu=src.dup,gpu=src.dup;
        foreach(mode;0..3) {
            auto threads=configure(c,composed.map[0].ptr,-1);
            auto pipe=ctx.video(w,h,c);
            enforce(threads>=0,"OpenCV initialization");
            Timing refTime,refResident,resident,total;
            ulong sum,alphaSum;
            int peak,alphaPeak;
            foreach(t;-5..60) {
                int frame=max(0,t);
                auto rgb=raw[frame*n*3..(frame+1)*n*3];
                if(c==3)src[]=rgb[];
                else foreach(i;0..n) {
                    src[i*4]=rgb[i*3];src[i*4+1]=rgb[i*3+1];src[i*4+2]=rgb[i*3+2];
                    src[i*4+3]=cast(ubyte)(i%w+frame*7);
                }
                auto sw=StopWatch(AutoStart.yes);
                version(CVcuda) auto cudaNs=compareCuda(mode,w,h,src.ptr,cpu.ptr,t<=0);
                else compareFrame(mode,w,h,c,src.ptr,cpu.ptr,t<=0);
                auto rc=sw.peek.total!"nsecs";
                version(CVcuda) {
                    enforce(cudaNs>=0,"OpenCV CUDA execution");
                    if(t>=0)refResident.add(cudaNs);
                }
                auto initial=ctx.stats;
                sw.reset();
                pipe.upload(src);
                auto start=sw.peek.total!"nsecs";
                if(mode!=1)pipe.curve(a).curve(b).curve(d);
                if(mode!=0)pipe.blur(1.5);
                if(mode==2)pipe.temporal(64,t<=0);
                pipe.execute();
                auto finish=sw.peek.total!"nsecs";
                pipe.download(gpu);
                auto elapsed=sw.peek.total!"nsecs";
                if(t<0)continue;
                enforce(ctx.stats.uploads==initial.uploads+1 && ctx.stats.downloads==initial.downloads+1
                    && ctx.stats.dispatches==initial.dispatches+(mode==0?1:2) && ctx.stats.allocations==initial.allocations);
                refTime.add(rc);resident.add(finish-start);total.add(elapsed);
                foreach(i,v;cpu) {
                    int err=abs(int(v)-gpu[i]);
                    sum+=err;peak=max(peak,err);
                    if(c==4 && i%4==3){alphaSum+=err;alphaPeak=max(alphaPeak,err);}
                }
            }
            writef("%d,%s",c,["curve","blur","video"][mode]);
            version(CVcuda) refResident.print();
            else writef(",%d",threads);
            refTime.print();resident.print();total.print();
            writefln(",%.7f,%d,%.7f,%d",sum/(60.0*n*c),peak,alphaSum/(60.0*n),alphaPeak);
            version(CVcuda) closeCuda();
            enforce(peak <= [0,1,3][mode]);
            ctx.reset();
        }
    }
}
