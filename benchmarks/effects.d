import kiriscope;
import kiriscope.compute;
import std.algorithm;
import std.datetime.stopwatch;
import std.stdio;
import std.exception;

void main(string[] args) {
    auto ctx = Context.open(Backend.cuda,args.length>1 ? args[1] : "kiri_cuda.dll");
    scope(exit) ctx.close();
    auto frame = Image(1920,1080,3);
    foreach (i,ref v; frame.pixels) v = cast(ubyte)(i*37+i/23);
    ubyte[256] lift, invert, contrast;
    foreach (i;0..256) {
        lift[i] = cast(ubyte)min(255,i+12);
        invert[i] = cast(ubyte)(255-i);
        contrast[i] = cast(ubyte)clamp(2*i-100,0,255);
    }
    auto expected = frame.gray();
    foreach (ref v; expected.pixels) v = contrast[invert[lift[v]]];
    long[][2] times;
    foreach (trial;0..35) foreach (pass;0..2) {
        int fused = (trial+pass)%2;
        ctx.reset();
        auto input = ctx.upload(frame);
        auto before = ctx.stats.dispatches;
        auto sw = StopWatch(AutoStart.yes);
        auto a = input.curve(lift);
        if (!fused) a.execute();
        auto b = a.curve(invert);
        if (!fused) b.execute();
        auto c = b.curve(contrast).execute();
        auto ns = sw.peek.total!"nsecs";
        enforce(ctx.stats.dispatches-before == (fused ? 1 : 3));
        enforce(c.download().pixels == expected.pixels);
        if (trial>=5) times[fused] ~= ns;
    }
    foreach (k,ref t; times) {
        t.sort;
        writeln(k?"fused":"separate",",",t[15]/1000.,",",t[28]/1000.);
    }
}
