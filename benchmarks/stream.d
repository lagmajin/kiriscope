import kiriscope.decode;
import std.stdio, std.datetime.stopwatch, std.algorithm, std.exception, std.conv;

void main(string[] args){
    enforce(args.length==5 || (args.length==6 && ["async","double","triple","event","direct"].canFind(args[5])),"stream input.mp4 fpsNum fpsDen trials [async|double|triple|event|direct]");
    writeln("trial,mode,frames,bytes,seconds,fps,p95_ms");
    foreach(i;1..args[4].to!int+1)foreach(mode;[DisplayMode.sourceLinear,DisplayMode.rec709]){
        auto file=File("build/"~mode.to!string~".hevc","wb");
        auto bridge=new NvBridge("build/kiri_nv.dll",args[1],args.length==6 && args[5]=="direct"?NvTarget.encodeOnly:NvTarget.directX12);
        scope(exit)bridge.close();
        bridge.setDisplay(DisplaySettings(mode));
        NvFrame f;
        double[] times;
        long bytes;
        auto clock=StopWatch(AutoStart.yes);
        int queued;
        int buffers=args.length==5?1:(args[5]=="triple" || args[5]=="event" || args[5]=="direct")?3:args[5]=="double"?2:1;
        while(true){
            auto start=clock.peek;
            bool advanced=bridge.next(f);
            while(queued && (!advanced || queued==buffers)){
                queued--;
                auto prev=bridge.collectEncode();
                file.rawWrite(prev);bytes+=prev.length;
            }
            if(!advanced)break;
            if(!times.length)bridge.beginEncode(args[2].to!int,args[3].to!int,18,buffers);
            if(args.length==6){
                bridge.queueEncode(args[5]=="event");queued++;
            }else{
                auto packet=bridge.encodeFrame();
                file.rawWrite(packet);bytes+=packet.length;
            }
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
