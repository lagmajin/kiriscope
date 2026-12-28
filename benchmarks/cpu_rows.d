import kiriscope, kiriscope.cpu;
import std.stdio,std.exception,std.datetime.stopwatch,std.math,std.algorithm;
import std.string : fromStringz;

extern(C) const(char)* referenceVersion();
extern(C) void referenceThreads(int n);
extern(C) double reference(int,ubyte*,int,int,int,int,double*,size_t);

double median(double delegate() run){
    run();
    double[7] times;
    foreach(ref t;times)t=run();
    sort(times[]);
    return times[3];
}

void main(){
    writeln(referenceVersion().fromStringz);
    auto log=File("build/cpu_rows.csv","w");
    log.writeln("width,height,channels,filter,threads,avx2,bands,workspace_bytes,old_us,new_us,opencv1_us,opencv8_us,max_old,max_cv");
    foreach(w;[640,1920])foreach(c;[1,3]){
        int h=w*9/16;
        auto src=Mat8(w+5,h, c).roi(2,0,w,h);
        uint seed=123;
        foreach(y;0..h)foreach(ref p;src.row(y)){
            seed=1664525*seed+1013904223;
            p=cast(ubyte)(seed>>24);
        }
        auto cv=new double[w*h*c];
        foreach(op;[2,3]){
            double oracle(){
                auto t=reference(op,src.row(0).ptr,w,h,c,cast(int)src.stride,cv.ptr,cv.length);
                enforce(t>=0);
                return t;
            }
            referenceThreads(1);
            auto cvTime=median(&oracle);
            auto single=cv.dup;
            referenceThreads(8);
            auto cvEight=median(&oracle);
            enforce(single==cv);
            Mat8 old,dst;
            auto oldTime=median({
                StopWatch sw;sw.start();
                old=op==2?src.gaussianBlur(3,1):src.boxBlur(3,3);
                sw.stop();
                return sw.peek.total!"nsecs"/1000.;
            });
            foreach(n;[0,1,4,8]){
                if(n==0 && op==3)continue;
                auto cpu=new CpuPipeline(max(n,1),n!=0);
                scope(exit)cpu.close();
                auto t=median({
                    StopWatch sw;sw.start();
                    if(op==2)cpu.gaussianInto(src,dst,3,1);
                    else cpu.boxInto(src,dst,3);
                    sw.stop();
                    return sw.peek.total!"nsecs"/1000.;
                });
                int diff,err;
                auto base=old.pixels;
                foreach(i,p;dst.pixels){
                    diff=max(diff,abs(int(p)-base[i]));
                    err=max(err,abs(int(p)-cast(int)cv[i]));
                }
                log.writefln("%s,%s,%s,%s,%s,%s,%s,%s,%.1f,%.1f,%.1f,%.1f,%s,%s",
                    w,h,c,op==2?"gaussian7":"box7",max(1,n),op==2 && cpu.usesAVX2,
                    cpu.lastBandCount,cpu.workspaceBytes,oldTime,t,cvTime,cvEight,diff,err);
                enforce(diff==0 && err<=(op==2?1:0));
            }
        }
    }
}
