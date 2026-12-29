import kiriscope.decode;
import std.stdio,std.datetime.stopwatch,std.algorithm,std.exception,std.conv;
extern(C) int copyP010Ref(const(void)*,int,void*,int,int,int);
void main(string[] args){
    enforce(args.length==4 || args.length==5 || args.length==6);
    bool fast=args.length==6 && args[5]=="fast";
    int paths=args.length>=5?4:3;
    auto log=File("build/hdr_queue.csv","w");
    log.writeln("trial,path,frames,bytes,ms_per_frame,fps,p95_ms,next_ms,collect_write_ms");
    foreach(rep;0..paths+1)foreach(i;0..paths){
        int mode=(i+rep)%paths;
        auto name=["pack","p010","opencv_cuda","previous"][mode];
        auto file=File("build/hdr_"~name~".hevc","wb");
        auto b=new NvBridge(mode==3?args[4]:"build/kiri_nv.dll",args[1],NvTarget.encodeOnly);
        scope(exit)b.close();
        NvFrame f;
        auto t=StopWatch(AutoStart.yes);
        int pending;
        long bytes;
        double[] times;
        long nextUs,collectUs;
        while(true){
            auto before=t.peek;
            bool have=b.next(f);
            auto after=t.peek;nextUs+=(after-before).total!"usecs";
            while(pending && (!have || pending==3)){
                if(mode==3)b.writeEncode(file);else b.waitWritten();
                --pending;
            }
            collectUs+=(t.peek-after).total!"usecs";
            if(!have)break;
            if(!times.length){
                b.beginEncode(args[2].to!int,args[3].to!int,18,3,fast && mode!=3);
                if(mode!=3)b.directOutput(file);
            }
            if(mode==0 || mode==3)b.queueEncode(mode==0);
            else b.queueSourceP010(mode==1?null:&copyP010Ref);
            pending++;
            times~=(t.peek-before).total!"usecs"/1000.;
        }
        b.finishEncode();bytes=file.tell();file.close();
        auto ms=t.peek.total!"usecs"/1000.;
        enforce(times.length>0);
        sort(times);
        if(rep)log.writefln("%d,%s,%d,%d,%.5f,%.3f,%.4f,%.4f,%.4f",rep,name,times.length,bytes,
            ms/times.length,1000*times.length/ms,times[(times.length-1)*95/100],nextUs/1000./times.length,collectUs/1000./times.length);
        log.flush();
    }
}
