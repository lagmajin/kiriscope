import kiriscope;
import std.stdio,std.string,std.datetime.stopwatch,std.algorithm,std.exception,std.math;

extern(C) void* refOpen(const(char)*);
extern(C) void refClose(void*);
extern(C) int refRead(void*,ubyte*,int,int,int,long*);

void main(string[] args){
    enforce(args.length==2);
    auto file=args[1];
    enum count=24;
    auto queue=new ResidentDecoder("build/kiri_decode.dll",file);
    scope(exit)queue.close();
    int w=queue.width,h=queue.height;
    writeln(w,"x",h);
    auto cv=refOpen(file.toStringz);
    enforce(cv !is null);
    scope(exit)refClose(cv);
    auto refFrame=Mat8(w,h,4);
    Mat8 dst;
    int err;
    ulong total;
    ResidentFrame f;
    enforce(queue.front(f)==QueueStatus.empty);
    int next;
    foreach(i;0..count){
        while(next<count && next-i<3){
            enforce(queue.submit(next==12)==DecodeStatus.submitted);
            next++;
        }
        if(next-i==3)enforce(queue.submit()==DecodeStatus.full);
        auto status=queue.front(f);
        if(status==QueueStatus.pending)status=queue.front(f,true);
        enforce(status==QueueStatus.ready && f.texture !is null);
        long pts;
        enforce(refRead(cv,refFrame.pixels.ptr,w,h,i==12,&pts)==1 && pts==f.pts);
        queue.download(dst);
        auto p=refFrame.pixels;
        foreach(j,v;dst.pixels){
            int e=abs(int(v)-p[j]);
            err=max(err,e);total+=e;
        }
    }
    double mae=double(total)/(count*w*h*4);
    enforce(queue.front(f)==QueueStatus.empty);
    // Drain delayed B-frames and verify presentation order through EOF.
    while(true){
        long pts;
        auto r=refRead(cv,null,w,h,0,&pts);
        auto status=queue.submit();
        if(status==DecodeStatus.end){enforce(r==0);break;}
        enforce(r==1 && status==DecodeStatus.submitted);
        enforce(queue.front(f,true)==QueueStatus.ready && f.pts==pts);
        queue.pop();
    }
    writeln("max=",err," mean=",mae);
    enforce(err<=5 && mae<=1);
    auto log=File("build/decode.csv","w");
    log.writeln("mode,width,height,frames,ms,max_abs_rgba,mae_rgba");
    foreach(mode;0..3){
        double[5] times;
        foreach(ref elapsed;times){
            StopWatch sw;
            if(mode==0){
                auto job=refOpen(file.toStringz);
                enforce(job !is null);
                scope(exit)refClose(job);
                long pts;
                sw.start();
                foreach(i;0..count)enforce(refRead(job,dst.pixels.ptr,w,h,i==12,&pts)==1);
                sw.stop();
            }else{
                auto job=new ResidentDecoder("build/kiri_decode.dll",file);
                scope(exit)job.close();
                int submitted,received;
                sw.start();
                while(received<count){
                    while(submitted<count){
                        auto status=job.submit(submitted==12);
                        if(status==DecodeStatus.full)break;
                        enforce(status==DecodeStatus.submitted);
                        submitted++;
                    }
                    enforce(job.front(f,true)==QueueStatus.ready);
                    if(mode==1)job.download(dst);else job.pop();
                    received++;
                }
                sw.stop();
            }
            elapsed=sw.peek.total!"nsecs"/1e6;
        }
        sort(times[]);
        log.writefln("%s,%s,%s,%s,%.3f,%s,%.6f",["opencv","readback","resident"][mode],
                     w,h,count,times[2],mode?err:0,mode?mae:0);
    }
}
