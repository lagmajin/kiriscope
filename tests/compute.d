module compute_tests;

import kiriscope;
import kiriscope.compute;
import std.exception : assertThrown;
import std.conv : to;
import std.stdio : writeln;

void main(string[] args) {
    auto backend = args.length > 1 ? to!Backend(args[1]) : Backend.cpu;
    auto ctx = Context.open(backend, args.length > 2 ? args[2] : null);
    scope(exit) ctx.close();
    if(backend==Backend.vulkan||backend==Backend.directX12){
        ubyte[21*21] a,b;
        foreach(i,ref v;a)v=cast(ubyte)(i*37);
        b[0..439]=a[2..441];
        int[4][] rows=[[10,10,10,10],[1,1,5,5]];
        ctx.parallax(a,b,21,rows);
        assert(rows[0]==[10,10,12,10]&&rows[1]==[1,1,5,5]);
        foreach(width;[15,19,32,65]){
            int height=width+2;
            auto prev=new ubyte[width*height],cur=prev.dup;
            foreach(i,ref pixel;prev)pixel=cast(ubyte)(i*17+i/width*41+i*i);
            foreach(i,ref pixel;cur)pixel=cast(ubyte)(i*53+i/width*29);
            int[4][] queries;
            foreach(y;0..height)foreach(x;0..width)queries~=[x,y,x,y];
            auto expected=queries.dup;
            foreach(ref row;expected){
                import kiriscope.sequence : parallaxMatch;
                auto result=parallaxMatch(prev,cur,width,row[0],row[1],row[2],row[3]);
                row[2]=result[0];row[3]=result[1];
            }
            auto resident=queries~queries;
            ctx.residentParallax(prev~cur~prev,width,height,resident);
            auto reversed=queries.dup;
            ctx.parallax(cur,prev,width,reversed);
            assert(resident==expected~reversed);
            auto stream=ctx.patchStream(width,height,cast(uint)queries.length);
            auto sample=queries.dup;
            assert(!stream.push(prev,sample));
            assert(stream.push(cur,sample)&&sample==expected);
            sample=queries.dup;
            assert(stream.push(prev,sample)&&sample==reversed);
            stream.restart();
            assert(!stream.push(cur,sample,true));
            sample=queries.dup;
            assert(stream.push(prev,sample,true)&&sample==reversed);
            sample=queries.dup;
            assert(stream.push(cur,sample,true)&&sample==expected);
            ctx.reset();
            assertThrown(stream.push(cur,sample));
            ctx.parallax(prev,cur,width,queries);
            assert(queries==expected);
        }
        ctx.trim();
    }
    foreach (channels; [1u, 3u]) foreach (width; [1u,17u,256u]) {
        auto image = Image(width, width == 1 ? 1 : 19, channels);
        foreach (i, ref p; image.pixels) p = cast(ubyte)(i*73 + i/11);
        auto chain = ctx.upload(image);
        auto expected = image.gray();
        image.pixels[] = 0;
        assert(chain.gray().download().pixels == expected.pixels);
        assert(chain.threshold(127).download().pixels == expected.threshold(127).pixels);
        assert(chain.edges().download().pixels == expected.edges().pixels);
        assert(chain.gray().edges().threshold(95).download().pixels ==
               expected.edges().threshold(95).pixels);
        assert(chain.threshold(1).edges().download().pixels == expected.threshold(1).edges().pixels);
        assert(chain.threshold(50).threshold(255).download().pixels ==
               expected.threshold(50).threshold(255).pixels);
        if (backend == Backend.cpu || backend == Backend.cuda) {
            ubyte[256] invert;
            foreach (i,ref v; invert) v = cast(ubyte)(255-i);
            auto before = ctx.stats.dispatches;
            auto fused = chain.edges().curve(invert).curve(invert).threshold(100);
            assert(fused.download().pixels == expected.edges().threshold(100).pixels);
            if (backend == Backend.cuda) assert(ctx.stats.dispatches == before+1);
            auto branch = chain.threshold(60).curve(invert);
            auto left = branch.edges();
            auto right = branch.curve(invert);
            invert[] = 0;
            auto refImage = expected.threshold(60);
            assert(right.download().pixels == refImage.pixels);
            foreach (ref p; refImage.pixels) p = cast(ubyte)(255-p);
            assert(left.download().pixels == refImage.edges().pixels);
            assertThrown(chain.curve(invert[0..10]));
        }
        ctx.reset();
        assertThrown(chain.gray());
    }
    ctx.trim();
    assert(ctx.stats.reservedBytes == 0);
    auto initial = ctx.stats;
    foreach (frame; 0 .. 50) {
        auto a = Image(17,19,3);
        foreach (i, ref p; a.pixels) p = cast(ubyte)(i + frame * 7);
        auto root = ctx.upload(a);
        auto sharedEdges = root.gray().edges();
        auto low = sharedEdges.threshold(30);
        auto high = sharedEdges.threshold(150);
        auto before = ctx.stats;
        low.execute();
        high.execute();
        sharedEdges.execute();
        if (backend != Backend.cpu) {
            assert(ctx.stats.uploads == initial.uploads + frame + 1);
            assert(ctx.stats.downloads == before.downloads);
            assert(ctx.stats.dispatches == before.dispatches + 3);
            assert(ctx.stats.allocations == initial.allocations + 4);
            assert(ctx.stats.reuses == initial.reuses + frame * 4);
        }
        ctx.trim(); // live handles must remain valid
        auto reference = a.edges();
        assert(low.download().pixels == reference.threshold(30).pixels);
        assert(high.download().pixels == reference.threshold(150).pixels);
        auto copy = sharedEdges.download();
        copy.pixels[] = 0;
        assert(sharedEdges.download().pixels == reference.pixels);
        if (backend != Backend.cpu) {
            assert(ctx.stats.dispatches == before.dispatches + 3);
            assert(ctx.stats.downloads == before.downloads + 4);
        }
        ctx.reset();
        assertThrown(low.execute());
    }
    auto small = Image(1,1);
    small.pixels[0] = 77;
    auto prior = ctx.stats;
    assert(ctx.upload(small).gray().download().pixels == [77]);
    if (backend != Backend.cpu) assert(ctx.stats.allocations == prior.allocations);
    ctx.reset();
    ctx.trim();
    assert(ctx.stats.reservedBytes == 0);
    if(backend!=Backend.cpu){
        auto img=Image(63,37);
        foreach(i,ref v;img.pixels)v=cast(ubyte)(i*53+i/7);
        auto expected=ctx.upload(img).gray().gaussianBlur().gaussianBlur().edges().download();
        ctx.reset();ctx.trim();
        ctx.recycleIntermediates=true;
        auto middle=ctx.upload(img).gray().gaussianBlur();
        auto branch=middle.gaussianBlur();
        auto a=branch.edges(),b=branch.threshold(105);
        assert(a.download().pixels==expected.pixels);
        auto count=ctx.stats.dispatches;
        b.execute();
        assert(ctx.stats.dispatches==count+1);
        auto cached=middle.download();
        ctx.reset();ctx.trim();
        ctx.recycleIntermediates=false;
        assert(cached.pixels==ctx.upload(img).gray().gaussianBlur().download().pixels);
        ctx.reset();ctx.trim();
    }
    auto stale = ctx.upload(Image(1,1)).gray();
    ctx.close();
    assertThrown(stale.download());
    writeln(backend, " passed");
}
