import kiriscope;
import kiriscope.compute;
import std.math;
import std.exception : assertThrown;
import std.stdio;

void main(string[] args) {
    auto ctx = Context.open(Backend.cuda,args.length>1 ? args[1] : "kiri_cuda.dll");
    scope(exit) ctx.close();
    auto gpu = new Kalman2D[257];
    auto z = new Point[gpu.length];
    foreach (i, ref k; gpu) k = Kalman2D(Point(i,2*i),Point(1,-1));
    auto cpu = gpu.dup;
    foreach (t; 0..40) {
        foreach (i, ref k; cpu) {
            k.predict();
            z[i] = Point(i+t*2,i-t*1.0);
            if ((i+t)%4) k.correct(z[i]);
            else z[i] = Point(double.nan,double.nan);
        }
        ctx.kalmanStep(gpu,z);
        foreach (i,k; gpu) {
            assert(abs(k.position.x-cpu[i].position.x)<1e-9);
            assert(abs(k.velocity.y-cpu[i].velocity.y)<1e-9);
            assert(abs(k.sigma-cpu[i].sigma)<1e-9);
        }
    }
    assertThrown(ctx.kalmanStep(gpu,z[1..$]));
    writeln("Kalman passed");
    auto a = Image(160,128), b = Image(160,128);
    uint seed = 71;
    foreach (ref v; a.pixels) {
        seed = 1664525*seed+1013904223;
        v = cast(ubyte)(seed >> 24);
    }
    a = a.blur(1.5);
    foreach (y; 4..128) foreach (x; 0..152)
        b.pixels[(y-4)*160+x+8] = a.pixels[y*160+x];
    Point[] points = [Point(80,64),Point(1,1),Point(96,76)];
    auto matches = ctx.matchTemplates(a,b,points,points,16);
    foreach (i,m; matches) {
        auto r = matchTemplate(a,b,points[i],points[i],16);
        assert(m.found == r.found && m.position == r.position);
        if (m.found) assert(abs(m.score-r.score)<1e-9 && abs(m.runnerUp-r.runnerUp)<1e-9);
    }
    assert(matches[0].found && matches[0].position == Point(88,60) && !matches[1].found);
    assertThrown(ctx.matchTemplates(a,b,points,points,65));
    writeln("NCC passed");
    auto results = ctx.opticalFlow(a,b,points);
    auto reference = opticalFlow(a,b,points);
    foreach (i,t; results) {
        assert(t.found == reference[i].found);
        if (t.found) assert(hypot(t.position.x-reference[i].position.x,
                                  t.position.y-reference[i].position.y)<1e-6);
    }
    assert(results[0].found && !results[1].found);
    assertThrown(ctx.opticalFlow(a,b,points,8));
    writeln("Flow passed");
}
