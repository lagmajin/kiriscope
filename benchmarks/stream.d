import kiriscope.decode;
import std.stdio, std.datetime.stopwatch, std.algorithm, std.exception, std.conv;

void main(string[] args){
    enforce(args.length==5,"stream input.mp4 fpsNum fpsDen trials");
    writeln("trial,mode,frames,bytes,seconds,fps,p95_ms");
    foreach(i;1..args[4].to!int+1)foreach(mode;[DisplayMode.sourceLinear,DisplayMode.rec709]){
        auto file=File("build/"~mode.to!string~".hevc","wb");
        auto bridge=new NvBridge("build/kiri_nv.dll",args[1],NvTarget.directX12);
        scope(exit)bridge.close();
        bridge.setDisplay(DisplaySettings(mode));
        NvFrame f;
        double[] times;
        long bytes;
        auto clock=StopWatch(AutoStart.yes);
        while(true){
            auto start=clock.peek;
            if(!bridge.next(f))break;
            if(!times.length)bridge.beginEncode(args[2].to!int,args[3].to!int);
            auto packet=bridge.encodeFrame();
            file.rawWrite(packet);
            bytes+=packet.length;
            times~=(clock.peek-start).total!"usecs"/1000.;
        }
        bridge.finishEncode();
        file.close();
        auto seconds=clock.peek.total!"usecs"/1e6;
        enforce(times.length>0);
        sort(times);
        writefln("%s,%s,%s,%s,%.6f,%.3f,%.3f",i,mode,times.length,bytes,seconds,times.length/seconds,times[(times.length-1)*95/100]);
    }
}
