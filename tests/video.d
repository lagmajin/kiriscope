import std.conv : to;
import kiriscope.compute;
import kiriscope : Image;
import std.exception : assertThrown;
import std.stdio;
import std.math : abs;

void main(string[] args) {
    auto ctx=Context.open(args.length>2?args[2].to!Backend:Backend.cuda,args.length>1?args[1]:"kiri_cuda.dll");
    scope(exit) ctx.close();
    foreach (c; [3u,4u]) {
        auto pipe=ctx.video(67,35,c);
        auto src=new ubyte[67*35*c], dst=src.dup;
        foreach(i,ref v;src) v=cast(ubyte)(i*71+i/13);
        auto a=ColorCurve.identity(), b=a;
        foreach(k;0..4) foreach(i;0..256) {
            a.map[k][i]=cast(ubyte)(i+19*k);
            b.map[k][i]=cast(ubyte)(255-i);
        }
        assertThrown(pipe.curve(a));
        assertThrown(pipe.upload(src[1..$]));
        auto before=ctx.stats;
        pipe.upload(src).curve(a).curve(b).curve(a).download(dst);
        assert(ctx.stats.dispatches==before.dispatches+1);
        foreach(i,v;src) {
            auto k=i%c;
            assert(dst[i]==a.map[k][b.map[k][a.map[k][v]]]);
        }
        auto expected=dst.dup;
        auto calls=ctx.stats.dispatches;
        pipe.upload(src).curve(a).curve(b).curve(a).blur(1.5).download(dst);
        assert(ctx.stats.dispatches==calls+2);
        foreach(k;0..c) {
            auto plane=Image(67,35);
            foreach(i,ref v;plane.pixels) v=expected[i*c+k];
            plane=plane.blur(1.5);
            foreach(i,v;plane.pixels) assert(abs(int(v)-dst[i*c+k])<=1);
        }
        auto allocations=ctx.stats.allocations;
        pipe.upload(src).blur(1).download(dst);
        assert(ctx.stats.allocations==allocations);
        assertThrown(pipe.blur(11));
        auto split=ctx.video(67,35,c);
        auto refFrame=dst.dup;
        foreach (t;0..6) {
            src[t]=cast(ubyte)(t*15);
            auto count=ctx.stats.dispatches;
            pipe.upload(src).curve(a).blur(1.5).temporal(64,t==3).download(dst);
            assert(ctx.stats.dispatches==count+2);
            split.upload(src).curve(a).execute().blur(1.5).execute().temporal(64,t==3).download(refFrame);
            assert(dst==refFrame);
        }
        ctx.reset();
        assertThrown(pipe.download(dst));
    }
    import kiriscope : Mat8;
    foreach(c;[3,4]){
        auto backing=Mat8(19,11,c);
        backing.fill(79);
        auto tile=backing.roi(2,1,13,9);
        auto pipeline=ctx.video(13,9,c);
        auto lut=ColorCurve.identity();
        foreach(i,ref p;lut.map[0])p=cast(ubyte)(255-i);
        pipeline.upload(tile).curve(lut).downloadTo(tile);
        foreach(y;0..11)foreach(x;0..19){
            bool inside=x>=2 && x<15 && y>=1 && y<10;
            assert(backing[y,x,0]==(inside?176:79));
            assert(backing[y,x,c-1]==79);
        }
        Mat8 packed;
        pipeline.upload(tile.clone()).downloadTo(packed);
        assert(packed.pixels==tile.clone().pixels);
        assertThrown(pipeline.upload(backing));
    }
    auto rgba=ctx.video(3,1);
    ubyte[] edge=[255,0,0,0, 0,0,255,255, 255,0,0,0];
    auto result=edge.dup;
    rgba.upload(edge).blur(1,true).download(result);
    assert(result[0]==0 && result[2]==255 && result[3]>0 && result[3]<255);
    auto tiny=ctx.video(1,1,3);
    ubyte[] rgb=[23,77,192];
    tiny.upload(rgb).blur(10).download(result[0..3]);
    assert(result[0..3]==rgb);
    tiny.upload(rgb).temporal();
    ubyte[] black=[0,0,0];
    tiny.upload(black).temporal(128).download(result[0..3]);
    assert(result[0..3]==[12,39,96]);
    tiny.upload(black).temporal(128,true).download(result[0..3]);
    assert(result[0..3]==black);
    assertThrown(tiny.temporal(257));
    ctx.reset();ctx.trim();
    ctx.recycleIntermediates=true;
    auto first=ctx.video(16,16),second=ctx.video(16,16);
    auto light=new ubyte[16*16*4],dark=light.dup,check=light.dup;
    light[]=200;
    first.upload(light).temporal();
    second.upload(dark).temporal();
    first.upload(dark).blur(1).temporal(128).download(check);
    assert(check[0]==100);
    auto allocated=ctx.stats.allocations;
    second.upload(light).blur(1).temporal(128).download(check);
    assert(check[0]==100 && allocated==ctx.stats.allocations);
    first.close();first.close();
    assertThrown(first.upload(light));
    second.upload(dark).blur(1).temporal(128).download(check);
    assert(check[0]==50);
    second.close();ctx.trim();
    assert(ctx.stats.reservedBytes==0);
    writeln("RGB/RGBA curves, blur and resident history passed");
}
