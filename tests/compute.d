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
    auto stale = ctx.upload(Image(1,1)).gray();
    ctx.close();
    assertThrown(stale.download());
    writeln(backend, " passed");
}
